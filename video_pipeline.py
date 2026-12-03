"""Single-input video sampling and recording. Source timestamps are in seconds."""
from __future__ import annotations

from collections import deque
import io
import math
from pathlib import Path
import queue
import re
import shutil
from urllib.parse import urlsplit

from PIL import Image, ImageChops

from media_runtime.capture import FFmpegCapture
from event_media import EventMedia


def _motion(jpeg, previous):
    with Image.open(io.BytesIO(jpeg)) as image:
        gray = image.convert("L").resize((96, 54), Image.Resampling.BOX)
    if previous is None:
        return gray, 0.0, None
    changed = ImageChops.difference(previous, gray).point([0] * 22 + [255] * 234)
    width, height = changed.size
    fraction = changed.histogram()[255] / (width * height)
    box = changed.getbbox()
    if box:
        box = [round(value / size, 4) for value, size in zip(box, (width, height, width, height))]
    return gray, fraction, box


def iter_frames(source, output_dir=None, *, camera_id="cam1", stop_event=None,
                max_seconds=None, decoder="h264_taco", rtsp_transport="tcp",
                source_start=None, ffmpeg=None, segment_seconds=2,
                motion_threshold=0.035, max_frame_width=960, media_store=None, on_preview=None,
                live_preview=None, source_width=None, source_height=None, decoder_scale_width=0,
                analysis_window=None):
    """Yield RAM-backed frames, with current JPEG bytes and leased recording history.

    on_preview(jpeg, epoch) is called by the reader immediately on each sampled
    frame. The analysis path waits for a finalized GOP covering the post-roll.
    Optional analysis_window returns (generation or None, monotonic start).
    Changing the generation discards old pending frames and resets motion history.
    Pass an explicit EventMedia owner when keeping frame leases beyond iteration.
    Closing the generator stops capture. Its own work contains no disk writes.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", camera_id):
        raise ValueError("invalid camera_id")
    if not math.isfinite(motion_threshold) or not 0 < motion_threshold <= 1:
        raise ValueError("motion_threshold must be in (0, 1]")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be positive")
    if source_start is not None and not math.isfinite(source_start):
        raise ValueError("invalid source_start")
    source = str(source)
    scheme = urlsplit(source).scheme
    if scheme and scheme not in {"rtsp", "rtsps"}:
        raise ValueError("source must be a local file or RTSP URL")
    live = scheme in {"rtsp", "rtsps"}
    if not live:
        source = str(Path(source).expanduser().resolve(strict=True))
        if not Path(source).is_file():
            raise ValueError("video file required")
    software = decoder in ("h264", "hevc")
    if ffmpeg is None:
        vendor_binary = Path("/usr/local/bin/ffmpeg")
        ffmpeg = vendor_binary if vendor_binary.is_file() else (shutil.which("ffmpeg") or "ffmpeg")
    own_store = media_store is None
    store = media_store if media_store is not None else EventMedia(output_dir)
    store.ffmpeg = str(ffmpeg)
    settings = {
        "ffmpeg": str(ffmpeg), "allow_software": software,
        "rtsp_timeout_option": "-timeout" if software else "-stimeout",
        "min_free_bytes": 16 * 1024**2, "queue_size": 8, "sample_fps": 1,
        "segment_seconds": segment_seconds, "max_frame_width": max_frame_width,
        "duration_limit": max_seconds, "stream_segment_index": True,
        "metadata_timeout_seconds": 12 if live else 60,
        "check_budget": store.check_budget, "on_preview": on_preview, "live_preview":live_preview,
    }
    if not software and decoder_scale_width and source_width and source_height:
        w, h, target = int(source_width), int(source_height), int(decoder_scale_width)
        if not (0 < w <= 8192 and 0 < h <= 8192 and 224 <= target <= 4096):
            raise ValueError("硬解分析分辨率无效")
        if target < w:
            # The hardware scaler operates on the decode branch. Preview and
            # recording map the original compressed video packets independently.
            width = target // 2 * 2
            height = max(2, 2 * round(h * width / w / 2))
            settings["decoder_size"] = (width, height)
    camera = dict(id=camera_id, url=source, decoder=decoder, rtsp_transport=rtsp_transport)

    def on_segment(record):
        if capture.first_source_offset is not None:
            record["start_offset"] = max(record["start_offset"], capture.first_source_offset)
        store.add_segment(record)

    capture = FFmpegCapture(camera, settings, store.stage, on_segment,
                            local_file=not live, source_start=source_start)
    pending = deque()
    pending_bytes = 0
    generation = None
    previous = None
    missing = 0
    try:
        capture.start()
        while True:
            stopping = stop_event is not None and stop_event.is_set()
            if stopping and not capture.finished.is_set():
                capture.stop()
            frame = None
            if not capture.finished.is_set() or not capture.frames.empty():
                try:
                    frame = capture.frames.get(timeout=0.2)
                except queue.Empty:
                    pass
            current, since = analysis_window() if analysis_window else (0, 0.0)
            if current != generation:
                pending.clear()
                pending_bytes = 0
                previous = None
                generation = current
            if frame is not None and current is not None and (
                frame.received_monotonic is None or frame.received_monotonic >= since
            ):
                previous, motion, box = _motion(frame.jpeg, previous)
                pending.append((frame, motion, box, "motion" if motion >= motion_threshold else "periodic"))
                pending_bytes += len(frame.jpeg)
                if pending_bytes > min(24 * 1024**2, store.ram_limit_bytes // 3):
                    raise RuntimeError("录像长时间未封存，内存关键帧缓冲已满，请检查源 GOP")
            while pending:
                sample, motion, box, kind = pending[0]
                ready, segments = store.window(sample.source_offset, capture.finished.is_set())
                if not ready:
                    break
                pending.popleft()
                pending_bytes -= len(sample.jpeg)
                if not segments:
                    missing += 1
                    continue
                yield store.frame({
                    "timestamp": sample.timestamp, "offset": sample.source_offset,
                    "received_monotonic": sample.received_monotonic,
                    "motion": round(motion, 6), "motion_box": box, "kind": kind,
                    "session": capture.session, "camera_id": camera_id, "decoder": decoder,
                    "timestamp_origin": "supplied" if source_start is not None else "ingest_clock",
                    "capture_drops": capture.dropped_frames + missing, "analysis_generation": generation,
                }, sample.jpeg, segments)
            if capture.finished.is_set() and capture.frames.empty() and frame is None:
                if capture.error and not stopping:
                    raise RuntimeError(capture.error)
                break
    finally:
        capture.stop()
        if own_store:
            store.close()
