"""Interruptible local board calls with a reusable, process-isolated model."""

from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from PIL import Image, ImageOps

from .contract import check_profile, plain

PACKAGE = Path(__file__).resolve().parent
DEFAULT_MODEL = PACKAGE.parent / "models" / "internvl35" / "current"
NEUTRAL = (124, 116, 104)


@contextmanager
def tile(source):
    with Image.open(
        io.BytesIO(source) if isinstance(source, bytes) else source
    ) as opened:
        if not (0 < opened.width * opened.height <= 50_000_000):
            raise ValueError("输入图片尺寸无效")
        rgb = ImageOps.exif_transpose(opened).convert("RGB")
    scale = 448 / max(rgb.size)
    rgb = rgb.resize(
        tuple(max(1, round(n * scale)) for n in rgb.size), Image.Resampling.BICUBIC
    )
    canvas = Image.new("RGB", (448, 448), NEUTRAL)
    canvas.paste(rgb, ((448 - rgb.width) // 2, (448 - rgb.height) // 2))
    root = (
        "/dev/shm"
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)
        else None
    )
    with tempfile.TemporaryDirectory(prefix="ea-vlm-tile-", dir=root) as folder:
        # Every actual request gets a new path: the vendor runtime may skip its
        # visual encoder when the path repeats, even when file bytes have changed.
        name = Path(folder) / "tile.png"
        canvas.save(name, format="PNG", compress_level=1)
        yield name


class VisualRunner:
    def __init__(self, model_dir=None, timeout=None, background=False):
        self.model_dir = Path(
            model_dir or os.environ.get("DEMO_VLM_MODEL_DIR") or DEFAULT_MODEL
        ).resolve()
        self.timeout = float(
            timeout or os.environ.get("DEMO_VLM_TIMEOUT_SECONDS", "180")
        )
        self.background = bool(background)
        self._state = threading.RLock()
        self._requests = threading.RLock()
        self._process = None
        self._sock = None
        self._mode = None
        self._leased_process = None

    @property
    def is_loaded(self):
        """True while our native child is loading or serving an admitted model."""
        with self._state:
            return self._process is not None and self._process.poll() is None

    @contextmanager
    def resident_image(self):
        """Pin the current image engine for one borrowed request, with no fallback load."""
        with self._requests:
            with self._state:
                previous = self._leased_process
                ready = self.is_loaded and self._mode == "image"
                if ready:
                    self._leased_process = self._process
            try:
                yield ready
            finally:
                with self._state:
                    self._leased_process = previous

    def _start(self, mode):
        with self._state:
            if self._leased_process is not None and (
                self._process is not self._leased_process
                or not self.is_loaded
                or self._mode != mode
            ):
                raise RuntimeError("常驻图像引擎已释放，本次排序无法继续")
            if self._process and self._process.poll() is None and self._mode == mode:
                return self._sock
            self.close()
            check_profile(self.model_dir)
            parent, child = socket.socketpair()
            env = os.environ.copy()
            env["LD_LIBRARY_PATH"] = "/usr/local/lib:" + env.get("LD_LIBRARY_PATH", "")
            env["PYTHONPATH"] = (
                str(PACKAGE.parent) + os.pathsep + env.get("PYTHONPATH", "")
            )
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["EA_VLM_CHILD_NICE"] = "10" if self.background else "0"
            try:
                self._process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "vlm_runtime.native",
                        str(child.fileno()),
                        str(self.model_dir),
                        mode,
                    ],
                    pass_fds=(child.fileno(),),
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=env,
                )
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            self._sock = parent
            self._mode = mode
            return parent

    def close(self):
        with self._state:
            s, p = self._sock, self._process
            self._sock = self._process = None
            if s:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                s.close()
            if p and p.poll() is None:
                try:
                    p.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        p.wait(timeout=0.35)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        p.wait(timeout=2)

    def _call(self, image, question, cancelled, deadline, mode="image"):
        if cancelled():
            raise InterruptedError("视觉推理已让出设备资源")
        with self._state:
            sock = self._start(mode)
            native_pid = self._process.pid
        started = time.monotonic()
        buf = bytearray()
        try:
            sock.sendall(
                json.dumps(
                    dict(image=str(image), question=question), ensure_ascii=False
                ).encode()
                + b"\n"
            )
            while True:
                if cancelled():
                    raise InterruptedError("视觉推理已让出设备资源")
                if time.monotonic() >= deadline:
                    raise TimeoutError("InternVL3.5 本次推理超时")
                if select.select([sock], [], [], 0.08)[0]:
                    chunk = sock.recv(16384)
                    if not chunk:
                        raise RuntimeError("InternVL3.5 推理进程已退出")
                    buf.extend(chunk)
                    if len(buf) > 32768:
                        raise RuntimeError("视觉模型返回超出预期")
                    if buf.endswith(b"\n"):
                        break
            result = json.loads(buf)
            if "error" in result:
                raise RuntimeError(result["error"])
            result["native_pid"] = native_pid
            result["executed"] = True
            result["elapsed_ms"] = round(1000 * (time.monotonic() - started), 2)
            return result
        except BaseException:
            self.close()
            if cancelled():
                raise InterruptedError("视觉推理已让出设备资源") from None
            raise

    def release(self):
        self.close()

    def text(self, question, *, cancelled=lambda: False):
        """Use the mode selected by board validation. The neutral tile contains no camera data."""
        mode = os.environ.get("DEMO_VLM_TEXT_MODE", "neutral_tile")
        if mode not in ("neutral_tile", "text_engine"):
            raise ValueError("未知的视觉语言模型文本输入模式")
        t = time.monotonic()
        with self._requests:
            if mode == "text_engine":
                result = self._call(
                    "", plain(question), cancelled, t + self.timeout, mode="text"
                )
            else:
                raw = io.BytesIO()
                Image.new("RGB", (448, 448), NEUTRAL).save(raw, "PNG")
                with tile(raw.getvalue()) as inp:
                    result = self._call(
                        inp, plain(question), cancelled, t + self.timeout
                    )
        result.update(
            input_mode=mode, elapsed_ms=round(1000 * (time.monotonic() - t), 2)
        )
        return result

    def ask(self, image, question, cancelled=lambda: False):
        with self._requests:
            t = time.monotonic()
            with tile(image) as path:
                result = self._call(path, plain(question), cancelled, t + self.timeout)
            result["elapsed_ms"] = round(1000 * (time.monotonic() - t), 2)
            return result
