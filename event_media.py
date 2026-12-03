"""Private RAM-only capture and event-triggered, stream-copy clip export on Linux."""

from __future__ import annotations

from collections import deque
import fcntl
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import uuid


def _ram_directory():
    path = Path(os.environ.get("EA_MEDIA_TMPFS", "/dev/shm")).resolve(strict=True)
    # Check the filesystem containing the path, including bind-mounted tmpfs.
    fields = []
    for row in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = row.split(" - ", 1)
        mount = Path(left.split()[4].replace(r"\040", " "))
        if path == mount or mount in path.parents:
            fields.append((len(mount.parts), right.split()[0]))
    if not fields or max(fields)[1] not in {"tmpfs", "ramfs"}:
        raise RuntimeError("事件采集需要 tmpfs，普通帧和码流不能写入持久磁盘")
    parent = path / f"ea6530-event-media-{os.getuid()}"
    parent.mkdir(mode=0o700, exist_ok=True)
    st = parent.lstat()
    if parent.is_symlink() or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise RuntimeError("事件缓存目录必须为当前用户私有目录")
    return parent


class _Segment:
    def __init__(self, path, start, end):
        self.path = path
        self.start = start
        self.end = end

    def __del__(self):
        # The live ring and queued frames each hold a reference. The final
        # reference releases the file, so rotating the ring cannot break a clip.
        self.path.unlink(missing_ok=True)


class MediaFrame(dict):
    def __init__(self, values, segments):
        super().__init__(values)
        self.segments = segments
        self.stage_image = Path(values["path"])

    def release(self):
        self.segments = ()
        self.stage_image.unlink(missing_ok=True)
        self.pop("jpeg", None)

    def __del__(self):
        self.stage_image.unlink(missing_ok=True)


class EventMedia:
    """Use as one capture-session owner. close after inference/clip exports finish."""

    @staticmethod
    def _sweep_locked(parent):
        for old in parent.glob("run-*"):
            if not old.is_dir() or old.is_symlink():
                continue
            with (old / ".lease").open("a+b") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                shutil.rmtree(old)

    @classmethod
    def cleanup_stale(cls):
        """Also safe at service startup when no camera is currently enabled."""
        parent = _ram_directory()
        with (parent / ".registry").open("a+b") as registry:
            fcntl.flock(registry, fcntl.LOCK_EX)
            cls._sweep_locked(parent)

    def __init__(
        self,
        output_dir=None,
        *,
        history_seconds=24,
        padding_seconds=2,
        ram_limit_bytes=96 * 1024**2,
    ):
        if (
            history_seconds < 2 * padding_seconds
            or padding_seconds < 0
            or ram_limit_bytes < 4 * 1024**2
        ):
            raise ValueError("invalid event media limits")
        parent = _ram_directory()
        with (parent / ".registry").open("a+b") as registry:
            fcntl.flock(registry, fcntl.LOCK_EX)
            self._sweep_locked(parent)
            self.stage = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
            self._lease = (self.stage / ".lease").open("a+b")
            fcntl.flock(self._lease, fcntl.LOCK_EX)
        self.output = (
            Path(output_dir).resolve()
            if output_dir is not None
            else self.stage / "exports"
        )
        self.history_seconds = history_seconds
        self.padding_seconds = padding_seconds
        self.ram_limit_bytes = ram_limit_bytes
        self.segments = deque()
        self._lock = threading.RLock()
        self._export = threading.RLock()
        self._closed = False
        self.ffmpeg = "/usr/local/bin/ffmpeg"
        self._images = self.stage / "frames"
        self._images.mkdir()

    def check_budget(self, extra_bytes=0):
        # Include open, unfinished GOPs, queued-frame leases and pending exports.
        usage = 0
        for directory, _, files in os.walk(self.stage):
            for name in files:
                try:
                    usage += (Path(directory) / name).stat().st_blocks * 512
                except FileNotFoundError:
                    pass
        if usage + extra_bytes >= self.ram_limit_bytes:
            raise RuntimeError("单路事件内存缓存达到上限，已停止采集")

    def add_segment(self, record):
        with self._lock:
            p = self.stage / record["path"]
            self.segments.append(
                _Segment(p, record["start_offset"], record["end_offset"])
            )
            cutoff = record["end_offset"] - self.history_seconds
            while len(self.segments) > 1 and self.segments[0].end < cutoff:
                self.segments.popleft()

    def window(self, offset, finished):
        """Return (ready, lease tuple), waiting for post-roll unless capture ended."""
        with self._lock:
            if not self.segments:
                return finished, ()
            newest = self.segments[-1].end
            if not finished and newest < offset + self.padding_seconds:
                return False, ()
            if not any(s.start <= offset < s.end for s in self.segments):
                return finished or newest > offset, ()
            return True, tuple(
                s
                for s in self.segments
                if s.end > offset - self.history_seconds
                and s.start <= offset + self.padding_seconds
            )

    def frame(self, values, jpeg, segments):
        path = self._images / f'{round(values["offset"] * 1e6):015d}.jpg'
        path.write_bytes(jpeg)
        return MediaFrame(dict(values, path=str(path), jpeg=jpeg), segments)

    def _pieces(self, event, item):
        start = float(event.get("start_offset", item["offset"]))
        end = float(event.get("end_offset", item["offset"]))
        peak = float(event.get("peak_offset", end))
        if (
            not all(map(math.isfinite, (start, end, peak)))
            or end < start
            or not start <= peak <= end
        ):
            raise ValueError("invalid event range")
        with self._lock:
            if self._closed:
                raise RuntimeError("事件媒体会话已关闭")
            pool = {s.path: s for s in (*self.segments, *item.segments)}
        lower = max(start - self.padding_seconds, end - self.history_seconds)
        upper = end + self.padding_seconds
        pieces = sorted(
            (s for s in pool.values() if s.end > lower and s.start < upper),
            key=lambda s: s.start,
        )
        if not pieces or not any(s.start <= peak < s.end for s in pieces):
            raise RuntimeError("事件关键帧对应的码流已失效")
        return pieces

    def _clip_bytes(self, pieces):
        if len(pieces) == 1:
            return pieces[0].path.read_bytes()
        # Source filenames are generated inside the private run directory. Only
        # relative generated components are written into the concat manifest.
        with tempfile.TemporaryDirectory(prefix="clip-", dir=self.stage) as tmp:
            directory = Path(tmp)
            manifest = directory / "segments.ffconcat"
            manifest.write_text(
                "ffconcat version 1.0\n"
                + "".join(
                    "file '../" + str(s.path.relative_to(self.stage)) + "'\n"
                    for s in pieces
                )
            )
            target = directory / "clip.mp4"
            # Reserve space for the temporary remux before writing it. For
            # stream copy its size tracks the combined source segments.
            self.check_budget(sum(s.path.stat().st_size for s in pieces) + 256 * 1024)
            proc = subprocess.run(
                [
                    self.ffmpeg,
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(manifest),
                    "-map",
                    "0:v:0",
                    "-c:v",
                    "copy",
                    "-an",
                    "-movflags",
                    "+faststart",
                    "-y",
                    str(target),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=20,
            )
            if proc.returncode or not target.is_file():
                raise RuntimeError("事件短片封装失败")
            return target.read_bytes()

    def event_clip(self, event, item):
        """Return playable MP4 bytes; event bounds are source PTS. No persistent writes."""
        with self._export:
            pieces = self._pieces(event, item)
            content = self._clip_bytes(pieces)
            event["media_start_offset"] = pieces[0].start
            event["media_end_offset"] = pieces[-1].end
            return content

    def persist(self, item):
        """Save one event JPEG and surrounding clip. Absolute paths match iter_frames API."""
        with self._export:
            pieces = self._pieces({}, item)
            self.output.mkdir(mode=0o700, parents=True, exist_ok=True)
            stem = item["session"] + "-" + str(round(item["offset"] * 1e6))
            image = self.output / (stem + ".jpg")
            movie = self.output / (stem + ".mp4")
            if not movie.is_file():
                data = self._clip_bytes(pieces)
                needed = len(data) + len(item["jpeg"])
                if self.output.is_relative_to(self.stage):
                    self.check_budget(needed)
                elif shutil.disk_usage(self.output).free < needed + 128 * 1024**2:
                    raise RuntimeError("事件存储空间不足")
                for dest, payload in ((image, item["jpeg"]), (movie, data)):
                    part = dest.with_name("." + uuid.uuid4().hex + ".partial")
                    try:
                        part.write_bytes(payload)
                        part.replace(dest)
                    finally:
                        part.unlink(missing_ok=True)
            if not image.is_file():
                image.write_bytes(item["jpeg"])
            saved = {k: v for k, v in item.items() if k != "jpeg"}
            return dict(
                saved,
                path=str(image),
                recording=str(movie),
                recording_start=pieces[0].start,
                recording_end=pieces[-1].end,
                recording_offset=item["offset"] - pieces[0].start,
            )

    def close(self):
        with self._export, self._lock:
            if self._closed:
                return
            self._closed = True
            self.segments.clear()
            # Serialize directory removal with startup's abandoned-session sweep.
            with (self.stage.parent / ".registry").open("a+b") as registry:
                fcntl.flock(registry, fcntl.LOCK_EX)
                shutil.rmtree(self.stage, ignore_errors=True)
                self._lease.close()
