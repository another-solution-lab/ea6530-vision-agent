"""Read one fresh JPEG from a selected RTSP stream, without recording it."""
import io
import os
from pathlib import Path
import platform
import selectors
import shutil
import subprocess
import threading
import time

from PIL import Image

from camera_registry import connection

MAX_WIDTH, MAX_HEIGHT = 960, 540
MAX_BYTES = 1024 * 1024
TIMEOUT = 9.0
_slot = threading.BoundedSemaphore(1)


def _jpeg_from_pipe(pipe, deadline):
    data = bytearray()
    with selectors.DefaultSelector() as ready:
        ready.register(pipe, selectors.EVENT_READ)
        while True:
            left = deadline - time.monotonic()
            if left <= 0 or not ready.select(left):
                raise TimeoutError
            block = os.read(pipe.fileno(), min(65536, MAX_BYTES + 1 - len(data)))
            if not block:
                break
            data.extend(block)
            if len(data) > MAX_BYTES:
                raise ValueError("摄像头预览超过图片大小限制")
            if data.endswith(b"\xff\xd9"):
                break
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise ValueError("未能读取一张完整预览图，请刷新重试")
    # Verify the generated JPEG before passing even its dimensions to the client.
    with Image.open(io.BytesIO(data)) as frame:
        if frame.format != "JPEG" or frame.width > MAX_WIDTH or frame.height > MAX_HEIGHT:
            raise ValueError("摄像头预览的格式或尺寸无效")
        frame.load()
    return bytes(data)


def capture_snapshot(url, transport, *, codec=None, width=None, height=None):
    """Get a single JPEG with current credentials and an already selected TCP/UDP transport.

    Optional stream metadata from the connection check avoids another probe and
    allows the EA6530 decoder to scale the image before it reaches the CPU.
    """
    if transport not in ("tcp", "udp"):
        raise ValueError("请先检查摄像头连接并选择 TCP 或 UDP")
    try:
        url, _ = connection(url, transport)
    except ValueError:
        raise ValueError("视频流地址无效") from None
    if codec is not None and codec not in ("h264", "hevc"):
        raise ValueError("摄像头预览只支持 H.264 或 H.265")
    ffmpeg = os.environ.get("DEMO_FFMPEG") or shutil.which("ffmpeg")
    if not ffmpeg and Path("/usr/local/bin/ffmpeg").is_file():
        ffmpeg = "/usr/local/bin/ffmpeg"
    if not ffmpeg:
        raise ValueError("设备缺少摄像头预览解码器")
    if width is not None or height is not None:
        if not all(type(n) is int and 0 < n <= 8192 for n in (width, height)):
            raise ValueError("摄像头分辨率无效")
    args = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-rtsp_transport", transport,
            "-analyzeduration", "1000000", "-probesize", "1000000", "-threads", "1",
            "-max_pixels", "33554432"]
    if codec and platform.machine() == "riscv64":
        args.extend(["-c:v", codec + "_taco"])
        if width and height:
            scale = min(1.0, MAX_WIDTH / width, MAX_HEIGHT / height)
            if scale < 1:
                w, h = [max(2, int(n * scale) // 2 * 2) for n in (width, height)]
                args.extend(["-ch0_scale_width", str(w), "-ch0_scale_height", str(h)])
    args.extend(["-i", url, "-map", "0:v:0", "-an", "-sn", "-dn", "-frames:v", "1",
                 "-vf", "scale='min(960,iw)':'min(540,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                 "-filter_threads", "1", "-threads", "1", "-c:v", "mjpeg", "-q:v", "5",
                 "-f", "image2pipe", "pipe:1"])
    if not _slot.acquire(blocking=False):
        raise ValueError("正在读取另一张摄像头预览，请稍后刷新")
    try:
        deadline = time.monotonic() + TIMEOUT
        with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as proc:
            try:
                return _jpeg_from_pipe(proc.stdout, deadline)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=.4)
                    except subprocess.TimeoutExpired:
                        proc.kill()
    except TimeoutError:
        raise ValueError("等待摄像头预览超时，请检查视频流并刷新") from None
    except (OSError, subprocess.SubprocessError):
        # FFmpeg diagnostics and exception representations can include RTSP credentials.
        raise ValueError("摄像头预览读取失败，请检查视频流并刷新") from None
    finally:
        _slot.release()
