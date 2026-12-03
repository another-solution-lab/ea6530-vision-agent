"""TOPS FFmpeg decode, timestamped JPEGs and finalized MP4 segments.

Constructors never probe streams. A single MJPEG encoder feeds framecrc and
image2pipe tee slaves; PTS/time-base, packet size and Adler32 use a dedicated
pipe independent of logging. Samples and segment CSV retain the source clock.
"""
from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import queue
import re
import select
import shutil
import signal
import subprocess
import threading
import time
from typing import Callable
from urllib.parse import urlsplit
import uuid
import zlib

_TIME_BASE = re.compile(rb"#tb\s+0:\s*(\d+)/(\d+)\s*")
_CREDENTIAL_URL = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^\s/@]+(?::[^\s/@]*)?@")
_MAX_JPEG = 16 * 1024 * 1024
_MAX_LINE = 8192


def redact(message: str) -> str:
    return _CREDENTIAL_URL.sub(r"\1***@", message)


def ensure_free_space(data_dir: Path, settings: dict) -> None:
    minimum = int(settings.get("min_free_bytes", 2 * 1024**3))
    if minimum < 0:
        raise ValueError("min_free_bytes must be nonnegative")
    free = shutil.disk_usage(data_dir).free
    if free < minimum:
        raise RuntimeError(f"可用磁盘空间不足：剩余 {free} 字节，保留阈值 {minimum} 字节；采集已停止")


@dataclass(frozen=True)
class CapturedFrame:
    jpeg: bytes
    source_offset: float
    timestamp: float
    recording_session: str
    received_at: float | None = None
    received_monotonic: float | None = None


@dataclass(frozen=True)
class _Packet:
    pts: float
    size: int
    checksum: int


class FFmpegCapture:
    """Bounded per-input queue, with no implicit software decoder fallback."""

    def __init__(self, camera: dict, settings: dict, data_dir: Path,
                 on_segment: Callable[[dict], object], *, local_file: bool = False,
                 source_start: float | None = None):
        self.camera, self.settings = dict(camera), dict(settings)
        self.data_dir, self.on_segment = Path(data_dir).resolve(), on_segment
        self.local_file = local_file
        self.session = uuid.uuid4().hex
        self.source_start = float(source_start if source_start is not None else time.time())
        self.session_dir = self.data_dir / "recordings" / self.camera["id"] / self.session
        self.segment_list = self.session_dir / "segments.csv"
        queue_size = int(self.settings.get("queue_size", 2))
        if not 1 <= queue_size <= 16:
            raise ValueError("queue_size must be between 1 and 16")
        self._packet_timeout = float(self.settings.get("metadata_timeout_seconds", 60))
        if not math.isfinite(self._packet_timeout) or not 10 <= self._packet_timeout <= 600:
            raise ValueError("metadata_timeout_seconds must be between 10 and 600")
        self.frames: queue.Queue[CapturedFrame] = queue.Queue(maxsize=queue_size)
        self._packets: queue.Queue[_Packet] = queue.Queue(maxsize=64)
        self._metadata_done = threading.Event()
        self._stop, self._closed = threading.Event(), threading.Event()
        self.finished = threading.Event()
        self.process: subprocess.Popen | None = None
        self._metadata_pipe = None
        self._index_pipe = None
        self._live_pipe = None
        self._live_writer = None
        self._live_eof = threading.Event()
        self._index_eof = threading.Event()
        self._threads: list[threading.Thread] = []
        self._segment_lock, self._error_lock = threading.Lock(), threading.Lock()
        self._segment_cursor = self._segment_count = 0
        self._segment_pending = bytearray()
        self._diagnostics: deque[str] = deque(maxlen=12)
        self.error: str | None = None
        self.dropped_frames = self.received_frames = 0
        self.last_frame_at: float | None = None
        self.first_source_offset: float | None = None

    def command(self, metadata_fd: int = 3, index_fd=None, live_fd=None) -> list[str]:
        # Pure construction; start() supplies an actual inherited descriptor.
        if not isinstance(metadata_fd, int) or metadata_fd < 3:
            raise ValueError("metadata descriptor must be >=3")
        decoder = self.camera.get("decoder", "h264_taco")
        allowed = {"h264_taco", "hevc_taco"}
        if self.settings.get("allow_software", False):
            allowed.update({"h264", "hevc"})
        if decoder not in allowed:
            raise ValueError("decoder must explicitly be h264_taco or hevc_taco; software fallback is disabled")
        source = str(self.camera.get("url", ""))
        if not source or (not self.local_file and urlsplit(source).scheme not in {"rtsp", "rtsps"}):
            raise ValueError("camera input must be an RTSP URL or explicit import file")
        fps = float(self.camera.get("sample_fps", self.settings.get("sample_fps", 1)))
        width = int(self.settings.get("max_frame_width", 1280))
        segment_seconds = float(self.settings.get("segment_seconds", 10))
        if not math.isfinite(fps) or not 0.1 <= fps <= 5:
            raise ValueError("sample_fps must be between 0.1 and 5")
        if not 224 <= width <= 4096:
            raise ValueError("max_frame_width must be between 224 and 4096")
        if not 2 <= segment_seconds <= 120:
            raise ValueError("segment_seconds must be between 2 and 120")
        cmd = [str(self.settings.get("ffmpeg", "/usr/local/bin/ffmpeg")), "-hide_banner", "-nostdin",
               "-loglevel", "warning", "-nostats", "-y", "-filter_threads", "1", "-copyts", "-start_at_zero"]
        if not self.local_file:
            # Confirmed in the board's FFmpeg4.3 RTSP demuxer help: microseconds.
            transport = self.camera.get("rtsp_transport", self.settings.get("rtsp_transport", "tcp"))
            if transport not in {"tcp", "udp"}:
                raise ValueError("rtsp_transport must be tcp or udp")
            cmd += ["-rtsp_transport", transport, self.settings.get("rtsp_timeout_option", "-stimeout"), "7000000",
                    "-analyzeduration", "1200000", "-probesize", "1000000"]
        cmd += ["-c:v", decoder]
        if self.settings.get("decoder_size"):
            out_width, out_height = self.settings["decoder_size"]
            cmd += ["-ch0_scale_width", str(out_width), "-ch0_scale_height", str(out_height)]
        cmd += ["-i", source]
        if live_fd is not None:
            if self.settings.get("duration_limit") is not None:
                cmd += ["-t", str(self.settings["duration_limit"])]
            cmd += ["-map", "0:v:0", "-an", "-sn", "-dn", "-c:v", "copy"]
            if decoder.startswith("hevc"):
                cmd += ["-tag:v", "hvc1"]
            cmd += ["-f", "mp4", "-movflags", "+empty_moov+default_base_moof+frag_keyframe",
                    "-frag_duration", "400000", "-flush_packets", "1", f"pipe:{live_fd}"]
        if self.camera.get("record", True):
            # Explicit list_size0/non-M3U8 appends and flushes finalized entries.
            if self.settings.get("duration_limit") is not None:
                cmd += ["-t", str(self.settings["duration_limit"])]
            cmd += ["-map", "0:v:0", "-an", "-sn", "-dn", "-c:v", "copy", "-avoid_negative_ts", "disabled",
                    "-f", "segment", "-segment_time", str(segment_seconds), "-reset_timestamps", "1",
                    "-segment_format", "mp4", "-segment_format_options", "movflags=+faststart",
                    "-segment_list", f"pipe:{index_fd}" if index_fd is not None else str(self.segment_list),
                    "-segment_list_type", "csv", "-segment_list_size", "0",
                    str(self.session_dir / "segment-%06d.mp4")]
        # Metadata first + per-slave flush avoids deadlock while Python waits for
        # the size before reading a JPEG larger than the kernel pipe capacity.
        tee = (f"[f=framecrc:flush_packets=1:onfail=abort:use_fifo=0]pipe:{metadata_fd}|"
               "[f=image2pipe:flush_packets=1:onfail=abort:use_fifo=0]pipe:1")
        # Take the first real frame in each sampling interval. With -vsync 0
        # its PTS still describes the picture shown in the recording, including
        # VFR sources and gaps. The fps filter can synthesize or retime frames.
        vf = (f"select='isnan(prev_selected_t)+gte(t-prev_selected_t+0.000001,{1/fps:.8f})',"
              f"scale=w='min({width},iw)':h=-2")
        if self.settings.get("duration_limit") is not None:
            cmd += ["-t", str(self.settings["duration_limit"])]
        cmd += ["-map", "0:v:0", "-an", "-sn", "-dn", "-vf", vf, "-vsync", "0", "-c:v", "mjpeg",
                "-q:v", "3", "-threads", "1", "-avoid_negative_ts", "disabled", "-f", "tee", "-use_fifo", "0", tee]
        return cmd

    def start(self) -> None:
        if self.process is not None or self.finished.is_set():
            raise RuntimeError("capture was already started")
        read_fd, write_fd = os.pipe()
        index_fd = None
        live_fd = None
        try:
            self._metadata_pipe = os.fdopen(read_fd, "rb", buffering=0)
            if self.settings.get("stream_segment_index"):
                reader, index_fd = os.pipe()
                self._index_pipe = os.fdopen(reader, "rb", buffering=0)
                os.set_blocking(reader, False)
            live = self.settings.get("live_preview")
            if live is not None:
                reader, live_fd = os.pipe()
                self._live_pipe = os.fdopen(reader, "rb", buffering=0)
                os.set_blocking(reader, False)
                self._live_writer = live.writer(self.camera.get("decoder", "h264_taco").split("_")[0])
            command = self.command(write_fd, index_fd, live_fd)
            ensure_free_space(self.data_dir, self.settings)
            self.session_dir.mkdir(parents=True, exist_ok=False)
            self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                            stderr=subprocess.PIPE, pass_fds=tuple(x for x in (write_fd,index_fd,live_fd) if x is not None),
                                            start_new_session=True, bufsize=0)
            for pipe in (self.process.stdout, self.process.stderr, self._metadata_pipe):
                os.set_blocking(pipe.fileno(), False)
        except Exception:
            self._signal(signal.SIGKILL)
            try:
                if self.process is not None:
                    self.process.wait(timeout=5)
            finally:
                self._close_pipes()
                self.finished.set()
            raise
        finally:
            os.close(write_fd)  # Retaining a parent writer would hide metadata EOF.
            if index_fd is not None:
                os.close(index_fd)
            if live_fd is not None:
                os.close(live_fd)
        try:
            workers = [("metadata", self._read_metadata), ("stderr", self._read_stderr)]
            if self._index_pipe:
                workers.append(("index", self._read_segment_pipe))
            if self._live_pipe:
                workers.append(("live", self._read_live_pipe))
            workers.extend((("frames", self._read_frames), ("segments", self._watch_segments)))
            for name, target in workers:
                thread = threading.Thread(target=target, name=f"capture-{self.camera['id']}-{name}", daemon=True)
                thread.start()
                self._threads.append(thread)
        except Exception:
            self.stop()
            raise

    def _chunks(self, pipe, deadline=None):
        descriptor = pipe.fileno()
        while not self._closed.is_set() and (deadline is None or time.monotonic() < deadline):
            try:
                readable, _, _ = select.select([descriptor], [], [], 0.5)
                if readable:
                    chunk = os.read(descriptor, 65536)
                    if not chunk:
                        return
                    yield chunk
            except (OSError, ValueError):
                if not self._closed.is_set():
                    raise
                return

    def _lines(self, pipe, strict=True):
        pending = bytearray()
        for chunk in self._chunks(pipe):
            pending.extend(chunk)
            while b"\n" in pending:
                raw, _, rest = pending.partition(b"\n")
                pending[:] = rest
                if len(raw) > _MAX_LINE:
                    raise RuntimeError("FFmpeg pipe line exceeded limit")
                yield raw.strip()
            if len(pending) > _MAX_LINE:
                raise RuntimeError("unterminated FFmpeg pipe line exceeded limit")
        if pending.strip() and not self._stop.is_set():
            if strict:
                raise RuntimeError("FFmpeg pipe ended with an incomplete line")
            yield pending.strip()

    def _read_stderr(self) -> None:
        try:
            for raw in self._lines(self.process.stderr, strict=False):
                if raw:
                    self._diagnostics.append(redact(raw.decode("utf-8", errors="replace"))[-500:])
        except Exception as exc:
            if not self._stop.is_set():
                self._fail("FFmpeg diagnostics pipe failed: " + redact(str(exc)))

    def _read_metadata(self) -> None:
        time_base = None
        try:
            for raw in self._lines(self._metadata_pipe):
                if self._stop.is_set() or not raw:
                    continue  # Continue draining during SIGINT/trailer finalization.
                if raw.startswith(b"#"):
                    match = _TIME_BASE.fullmatch(raw)
                    if match:
                        current = tuple(map(int, match.groups()))
                        if min(current) <= 0 or (time_base is not None and current != time_base):
                            raise RuntimeError("invalid or changing FFmpeg packet time-base")
                        time_base = current
                    elif raw.startswith(b"#tb"):
                        raise RuntimeError("unexpected FFmpeg packet stream/time-base header")
                    elif raw.startswith(b"#codec_id 0:") and raw.split(b":", 1)[1].strip() != b"mjpeg":
                        raise RuntimeError("sample packet codec is not MJPEG")
                    continue
                if time_base is None:
                    raise RuntimeError("FFmpeg packet arrived before its time-base header")
                fields = raw.split(b",")
                if len(fields) < 6:
                    raise RuntimeError("incomplete FFmpeg framecrc packet record")
                stream, dts, pts, duration, size = (int(item.strip()) for item in fields[:5])
                checksum = int(fields[5].strip(), 16)
                if stream != 0 or not -(1 << 62) < pts < (1 << 62) or duration < 0:
                    raise RuntimeError("invalid FFmpeg packet stream/PTS/duration")
                if not 1 <= size <= _MAX_JPEG or not 0 <= checksum <= 0xffffffff:
                    raise RuntimeError("invalid FFmpeg packet size/checksum")
                offset = pts * time_base[0] / time_base[1]
                if not math.isfinite(offset):
                    raise RuntimeError("nonfinite FFmpeg packet timestamp")
                packet = _Packet(offset, size, checksum)
                # Preserve paired backpressure for slow imports; never drop only
                # metadata or only packet bytes when this queue is full.
                while not self._stop.is_set():
                    try:
                        self._packets.put(packet, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            if not self._stop.is_set():
                self._fail("FFmpeg packet metadata failed: " + redact(str(exc)))
        finally:
            self._metadata_done.set()

    def _next_packet(self) -> _Packet | None:
        deadline = time.monotonic() + self._packet_timeout
        while not self._stop.is_set():
            try:
                return self._packets.get(timeout=0.5)
            except queue.Empty:
                if self._metadata_done.is_set():
                    return None
                if time.monotonic() >= deadline:
                    raise RuntimeError("FFmpeg packet metadata timed out; refusing to invent an offset")
        return None

    def _packet_bytes(self, size: int) -> bytes | None:
        descriptor = self.process.stdout.fileno()
        deadline, data = time.monotonic() + self._packet_timeout, bytearray()
        while len(data) < size and not self._stop.is_set():
            if time.monotonic() >= deadline:
                raise RuntimeError("FFmpeg JPEG pipe timed out before its declared packet size")
            readable, _, _ = select.select([descriptor], [], [], 0.5)
            if readable:
                chunk = os.read(descriptor, min(65536, size - len(data)))
                if not chunk:
                    raise RuntimeError("FFmpeg JPEG pipe ended before its declared packet size")
                data.extend(chunk)
        return bytes(data) if len(data) == size else None

    def _read_frames(self) -> None:
        try:
            while not self._stop.is_set():
                packet = self._next_packet()
                if packet is None:
                    break
                jpeg = self._packet_bytes(packet.size)
                if jpeg is None:
                    break
                if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
                    raise RuntimeError("FFmpeg sampled packet is not a complete JPEG")
                if (zlib.adler32(jpeg, 0) & 0xffffffff) != packet.checksum:
                    raise RuntimeError("FFmpeg JPEG does not match its metadata checksum")
                received_at = time.time()
                if self.first_source_offset is None:
                    self.first_source_offset = packet.pts
                frame = CapturedFrame(jpeg, packet.pts, self.source_start + packet.pts, self.session,
                                      received_at, time.monotonic())
                self.received_frames += 1
                self.last_frame_at = received_at
                preview = self.settings.get("on_preview")
                if preview is not None:
                    preview(jpeg, frame.timestamp)
                if self.local_file:
                    while not self._stop.is_set():
                        try:
                            self.frames.put(frame, timeout=0.5)
                            break
                        except queue.Full:
                            continue
                else:
                    try:
                        self.frames.put_nowait(frame)
                    except queue.Full:
                        try:
                            self.frames.get_nowait()
                            self.dropped_frames += 1
                        except queue.Empty:
                            pass
                        try:
                            self.frames.put_nowait(frame)
                        except queue.Full:
                            self.dropped_frames += 1
        except Exception as exc:
            if not self._stop.is_set():
                self._fail(redact(str(exc)))
        finally:
            self._finish_process()

    def _finish_process(self) -> None:
        try:
            # Drain to unblock tee on SIGINT so MP4 trailers and CSV can finish.
            try:
                for _ in self._chunks(self.process.stdout, time.monotonic() + 10):
                    pass
            except (OSError, ValueError) as exc:
                # stop() may already have closed the descriptor. Still reap
                # FFmpeg and index every finalized segment below.
                if not self._stop.is_set():
                    self._set_error("FFmpeg drain failed: " + redact(str(exc)))
            try:
                code = self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._signal(signal.SIGKILL)
                code = self.process.wait(timeout=5)
            if not self._stop.is_set():
                if code:
                    self._set_error(f"FFmpeg exited {code}: " + " | ".join(list(self._diagnostics)[-4:]))
                elif self.received_frames == 0:
                    self._set_error("FFmpeg produced no timestamped sampled packets")
                elif not self.local_file and self.settings.get("duration_limit") is None:
                    self._set_error("RTSP 直播流意外结束，请检查摄像头连接、传输模式或并发会话限制")
        except Exception as exc:
            if not self._stop.is_set():
                self._set_error("FFmpeg shutdown failed: " + redact(str(exc)))
        finally:
            # A drain/reap failure must never bypass the final CSV sweep.
            try:
                self._refresh_segments(final=True)
            except Exception as exc:
                self._set_error("recording index failed: " + redact(str(exc)))
            finally:
                self._close_pipes()
                self.finished.set()

    def _index_segment(self, raw: bytes) -> None:
        row = next(csv.reader([raw.decode("utf-8", errors="strict")]), [])
        if not row:
            return
        if len(row) != 3:
            raise RuntimeError("invalid finalized segment CSV entry")
        start, end = float(row[1]), float(row[2])
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise RuntimeError("invalid finalized segment time range")
        path = Path(row[0])
        path = (self.session_dir / path if not path.is_absolute() else path).resolve()
        if not path.is_relative_to(self.session_dir.resolve()) or not path.is_file():
            raise RuntimeError("segment CSV points outside its session or the file is missing")
        self.on_segment({"id": f"{self.session}-{path.stem}", "session": self.session,
                         "camera_id": self.camera["id"], "path": str(path.relative_to(self.data_dir)),
                         "start_offset": start, "end_offset": end,
                         "started_at": self.source_start + start, "ended_at": self.source_start + end,
                         "source_start": self.source_start, "finalized": True})
        self._segment_count += 1

    def _refresh_segments(self, final: bool = False) -> None:
        if self._index_pipe is not None:
            if final and not self._index_eof.wait(3):
                raise RuntimeError("封存索引未完成")
            return
        if not self.camera.get("record", True) or not self.segment_list.exists():
            return
        with self._segment_lock:
            with open(self.segment_list, "rb") as handle:
                if os.fstat(handle.fileno()).st_size < self._segment_cursor:
                    raise RuntimeError("append-only segment CSV was unexpectedly truncated")
                handle.seek(self._segment_cursor)
                while True:
                    chunk = handle.read(65536)
                    if not chunk:
                        break
                    self._segment_cursor += len(chunk)
                    self._segment_pending.extend(chunk)
                    while b"\n" in self._segment_pending:
                        raw, _, rest = self._segment_pending.partition(b"\n")
                        if len(raw) > _MAX_LINE:
                            raise RuntimeError("segment CSV row exceeded limit")
                        self._index_segment(raw.rstrip(b"\r"))
                        self._segment_pending[:] = rest
                    if len(self._segment_pending) > _MAX_LINE:
                        raise RuntimeError("unterminated segment CSV row exceeded limit")
            if final and self._segment_pending.strip():
                raise RuntimeError("segment CSV ended with an incomplete finalized entry")

    def _read_segment_pipe(self):
        try:
            for line in self._lines(self._index_pipe):
                self._index_segment(line)
        except Exception as exc:
            self._fail("录像封存索引失败 " + redact(str(exc)))
        finally:
            self._index_eof.set()

    def _read_live_pipe(self):
        try:
            for chunk in self._chunks(self._live_pipe):
                self._live_writer.feed(chunk)
        except Exception as exc:
            if not self._stop.is_set():
                self._fail("直播分片读取失败 " + redact(str(exc)))
        finally:
            self._live_writer.finish()
            self._live_eof.set()

    def _watch_segments(self) -> None:
        next_disk_check = time.monotonic()
        while not self.finished.wait(0.25):
            try:
                budget = self.settings.get("check_budget")
                if budget:
                    budget()
                if time.monotonic() >= next_disk_check:
                    ensure_free_space(self.data_dir, self.settings)
                    next_disk_check = time.monotonic() + 5
                self._refresh_segments()
            except Exception as exc:
                self._fail(redact(str(exc)))
                return

    def _set_error(self, message: str) -> None:
        with self._error_lock:
            if self.error is None:
                self.error = message

    def _fail(self, message: str) -> None:
        self._set_error(message)
        self._stop.set()
        self._signal(signal.SIGINT)

    def _signal(self, sig: int) -> None:
        process = self.process
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass

    def _close_pipes(self) -> None:
        if self._live_pipe and any(t.name.endswith("-live") for t in self._threads):
            self._live_eof.wait(2)
        self._closed.set()
        if self._live_writer is not None:
            self._live_writer.finish()
        pipes = [self._metadata_pipe, self._index_pipe, self._live_pipe]
        if self.process is not None:
            pipes += [self.process.stdin, self.process.stdout, self.process.stderr]
        for pipe in pipes:
            if pipe is not None:
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass

    def stop(self) -> None:
        self._stop.set()
        self._signal(signal.SIGINT)
        process = self.process
        if process is not None:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._signal(signal.SIGKILL)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._set_error("FFmpeg process did not exit after SIGKILL")
        if self._index_pipe and process:
            self._index_eof.wait(3)
        self._close_pipes()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=2)
                if thread.is_alive():
                    self._set_error("capture worker exceeded its shutdown deadline")
        if not self.finished.is_set():
            try:
                self._refresh_segments(final=True)
            except Exception as exc:
                self._set_error("recording index failed: " + redact(str(exc)))
            self.finished.set()

    def status(self) -> dict:
        process = self.process
        code = process.poll() if process is not None else None
        return {"session": self.session, "pid": process.pid if process else None,
                "running": process is not None and code is None, "returncode": code,
                "received_frames": self.received_frames, "dropped_frames": self.dropped_frames,
                "last_frame_at": self.last_frame_at, "segments": self._segment_count,
                "error": self.error, "diagnostics": list(self._diagnostics)[-4:] if self.error else [],
                "recording_dir": str(self.session_dir.relative_to(self.data_dir))}
