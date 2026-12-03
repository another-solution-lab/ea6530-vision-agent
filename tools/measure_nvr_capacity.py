"""Eight independent RTSP sessions, H.264 passthrough preview, 1 Hz decoded motion and one full CN-CLIP encode/active camera/PTS second."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import functools
import io
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import queue
import re
import sys
import tempfile
import threading
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.environ.get("NVR_APP", "/opt/ea6530-semantic-demo"))
from clip_backend import ClipBackend
from event_detector import image_vector
from media_runtime.capture import FFmpegCapture
from video_pipeline import _motion


class Capture(FFmpegCapture):
    def command(self, *fds):
        cmd = super().command(*fds)
        if self.settings.get("native_size"):
            width, height = self.settings["native_size"]
            before_input = cmd.index("-i")
            cmd[before_input:before_input] = [
                "-ch0_scale_width", str(width), "-ch0_scale_height", str(height)
            ]
            vf = cmd.index("-vf") + 1
            cmd[vf] = cmd[vf].split(",scale=")[0]
        split = cmd.index("-i") + 2
        name = self.camera["id"]
        original = [
            "-map",
            "0:v:0",
            "-an",
            "-c:v",
            "copy",
            "-f",
            "hls",
            "-hls_time",
            "1",
            "-hls_list_size",
            "6",
            "-hls_flags",
            "delete_segments+independent_segments+temp_file",
            "-hls_segment_filename",
            str(self.data_dir / (name + "-%07d.ts")),
            str(self.data_dir / (name + ".m3u8")),
        ]
        return cmd[:split] + original + cmd[split:]


def irq():
    values = {}
    for line in Path("/proc/interrupts").read_text().splitlines():
        fields = line.split()
        if fields and fields[0].rstrip(":") in ("65", "66", "70", "71"):
            numbers = []
            for word in fields[1:]:
                if not word.isdigit():
                    break
                numbers.append(int(word))
            values[fields[0].rstrip(":")] = sum(numbers)
    return values


def system_cpu():
    fields = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    return sum(fields), fields[3] + fields[4]


def resources(pids):
    available = (
        int(
            re.search(
                r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text()
            ).group(1)
        )
        / 1024
    )
    rss = 0
    for pid in pids:
        try:
            rss += int(
                re.search(
                    r"VmRSS:\s+(\d+)", Path(f"/proc/{pid}/status").read_text()
                ).group(1)
            )
        except (FileNotFoundError, AttributeError):
            pass
    temp = []
    for t in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            temp.append(float(t.read_text()) / 1000)
        except OSError:
            continue
    npu = re.search(
        r"\|\s*(0x[0-9a-fA-F]+)\s*\|",
        Path("/sys/kernel/debug/viplite/dev0/mem_profile").read_text(),
    )
    return dict(
        available_mib=available,
        rss_mib=rss / 1024,
        npu_mib=int(npu.group(1), 16) / (1 << 20) if npu else None,
        temperature_c=max(temp, default=None),
    )


def pct(values, p=95):
    return round(float(np.percentile(values, p)), 3) if values else None


def seq(directory, i):
    try:
        lines = (directory / f"cam{i}.m3u8").read_text().splitlines()
        parts = [line for line in lines if line.endswith(".ts")]
        return int(parts[-1].rsplit("-", 1)[1][:-3]) if parts else -1
    except OSError:
        return -1


def run(args, output):
    clip = ClipBackend("ea6530-npu")
    measured = {}
    sdk = clip._image.api
    run_network = sdk.ta_runtime_run_network

    def timed_network(*params):
        started = time.monotonic()
        try:
            return run_network(*params)
        finally:
            measured["last_ms"] = 1000 * (time.monotonic() - started)

    sdk.ta_runtime_run_network = timed_network
    tasks = queue.Queue(maxsize=16)
    state = {"phase": None, "error": None}
    lock = threading.RLock()
    stop = threading.Event()
    capture = []
    seen = [0] * args.cameras
    lastseen = [None] * args.cameras
    sizes = [None] * args.cameras

    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(
        ("0.0.0.0", args.port), functools.partial(Quiet, directory=str(output))
    )
    threading.Thread(target=http.serve_forever, daemon=True).start()

    def feed(i, cap):
        gray = None
        previous = None
        while not stop.is_set() and not cap.finished.is_set():
            try:
                f = cap.frames.get(timeout=0.25)
            except queue.Empty:
                continue
            t = time.monotonic()
            if sizes[i] is None:
                with Image.open(io.BytesIO(f.jpeg)) as preview:
                    sizes[i] = preview.size
            gray, motion, _ = _motion(f.jpeg, gray)
            bucket = math.floor(f.source_offset + 1e-6)
            with lock:
                seen[i] += 1
                lastseen[i] = t
                p = state["phase"]
                if p is not None:
                    p["samples"][i].append((t, bucket, motion))
                    if i < p["n"] and bucket != previous:
                        try:
                            tasks.put_nowait((p, i, f.jpeg, t))
                        except queue.Full:
                            p["queue_drops"][i] += 1
                        p["peak_queue"] = max(p["peak_queue"], tasks.qsize())
                previous = bucket

    def infer():
        while not stop.is_set():
            try:
                p, i, jpeg, arrived = tasks.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                started = time.monotonic()
                vec = image_vector(clip, jpeg)
                if vec.shape != (512,) or not np.isfinite(vec).all():
                    raise RuntimeError("invalid NPU feature")
                ended = time.monotonic()
                with lock:
                    p["calls"][i].append(
                        (
                            (started - arrived) * 1e3,
                            (ended - started) * 1e3,
                            (ended - arrived) * 1e3,
                            measured["last_ms"],
                        )
                    )
            except BaseException as e:
                with lock:
                    state["error"] = str(e)
            finally:
                tasks.task_done()

    records = []
    try:
        threading.Thread(target=infer, daemon=True).start()
        for i in range(args.cameras):
            cap = Capture(
                dict(
                    id=f"cam{i}",
                    url=args.source,
                    decoder="h264_taco",
                    rtsp_transport=args.transport,
                    record=False,
                ),
                dict(
                    ffmpeg="/usr/local/bin/ffmpeg",
                    sample_fps=1,
                    max_frame_width=args.width,
                    native_size=args.native_size,
                    queue_size=8,
                    min_free_bytes=16 << 20,
                ),
                output,
                lambda entry: None,
            )
            cap.start()
            capture.append(cap)
            threading.Thread(target=feed, args=(i, cap), daemon=True).start()
            time.sleep(0.16)
        deadline = time.monotonic() + 45
        while min(seen) < 3 or min(seq(output, i) for i in range(args.cameras)) < 1:
            if (
                any(cap.error or cap.finished.is_set() for cap in capture)
                or time.monotonic() > deadline
            ):
                raise RuntimeError(
                    "preview startup failure "
                    + str(
                        [
                            (
                                seen[i],
                                seq(output, i),
                                c.error,
                                list(c._diagnostics)[-3:],
                            )
                            for i, c in enumerate(capture)
                        ]
                    )
                )
            time.sleep(0.5)
        print("8 streams ready", seen, flush=True)
        for n in args.tasks:
            p = dict(
                n=n,
                samples=[[] for _ in capture],
                calls=[[] for _ in capture],
                queue_drops=[0] * len(capture),
                peak_queue=0,
            )
            start = time.monotonic()
            first_irq = irq()
            start_seq = [seq(output, i) for i in range(len(capture))]
            dropped = [c.dropped_frames for c in capture]
            prev_cpu = system_cpu()
            usage = []
            ram = []
            pids = [os.getpid()] + [c.process.pid for c in capture]
            with lock:
                state["phase"] = p
            while time.monotonic() < start + args.seconds:
                time.sleep(0.5)
                if state["error"] or any(
                    c.error or c.finished.is_set() for c in capture
                ):
                    raise RuntimeError(
                        str(state["error"]) + " " + str([c.error for c in capture])
                    )
                cpu = system_cpu()
                if cpu[0] > prev_cpu[0]:
                    usage.append(
                        100 * (1 - (cpu[1] - prev_cpu[1]) / (cpu[0] - prev_cpu[0]))
                    )
                prev_cpu = cpu
                ram.append(resources(pids))
            with lock:
                state["phase"] = None
            window = time.monotonic() - start
            tasks.join()
            elapsed = time.monotonic() - start
            last_irq = irq()
            end_seq = [seq(output, i) for i in range(len(capture))]
            calls = [call for cam in p["calls"] for call in cam]
            counts = [len(x) for x in p["samples"]]
            gaps = [
                max([0] + [b[0] - a[0] for a, b in zip(cs, cs[1:])])
                for cs in p["samples"]
            ]
            skipped = [
                sum(max(0, b[1] - a[1] - 1) for a, b in zip(cs, cs[1:]))
                for cs in p["samples"]
            ]
            rec = dict(
                tasks=n,
                decoded_jpeg_sizes=sizes,
                native_scale=args.native_size,
                stage_begin_unix_s=time.time() - elapsed,
                window_s=round(window, 3),
                drain_s=round(elapsed - window, 3),
                selected_frames=counts,
                npu_encodes=[len(x) for x in p["calls"]],
                npu_per_wall_s=round(len(calls) / elapsed, 3),
                npu_core_irq_delta={k: last_irq[k] - v for k, v in first_irq.items()},
                jpeg_capture_drops=[
                    c.dropped_frames - v for c, v in zip(capture, dropped)
                ],
                pts_seconds_missing=skipped,
                queue_drops=p["queue_drops"],
                peak_waiting=p["peak_queue"],
                max_observed_sample_gap_s=[round(x, 3) for x in gaps],
                primitive_window_s=[
                    (min(x[1] for x in cs), max(x[1] for x in cs)) if cs else None
                    for cs in p["samples"]
                ],
                hls_segment_delta=[
                    end_seq[i] - start_seq[i] for i in range(len(capture))
                ],
                mean_cpu_pct=round(sum(usage) / len(usage), 2),
                peak_cpu_pct=max(usage),
                rss_peak_mib=max(x["rss_mib"] for x in ram),
                available_min_mib=min(x["available_mib"] for x in ram),
                npu_resident_mib=max(x["npu_mib"] for x in ram),
                max_temp_c=max(x["temperature_c"] for x in ram),
                npu_run_network_ms=dict(
                    p50=pct([x[3] for x in calls], 50), p95=pct([x[3] for x in calls])
                ),
                wait_ms=dict(
                    p50=pct([x[0] for x in calls], 50), p95=pct([x[0] for x in calls])
                ),
                full_encode_ms=dict(
                    p50=pct([x[1] for x in calls], 50), p95=pct([x[1] for x in calls])
                ),
                observation_to_vector_ms=dict(
                    p50=pct([x[2] for x in calls], 50), p95=pct([x[2] for x in calls])
                ),
                motion_gt_002=[sum(x[2] >= 0.002 for x in cs) for cs in p["samples"]],
            )
            records.append(rec)
            Path(args.out).write_text(json.dumps(records, indent=2))
            print(
                json.dumps(
                    dict(
                        n=n,
                        frames=counts,
                        encoded=rec["npu_encodes"],
                        hls=rec["hls_segment_delta"],
                        cpu=rec["mean_cpu_pct"],
                        p95=rec["observation_to_vector_ms"]["p95"],
                        drops=rec["queue_drops"],
                        gap=rec["pts_seconds_missing"],
                    )
                ),
                flush=True,
            )
            if (
                min(counts) < args.seconds * 0.70
                or max(rec["queue_drops"]) > 0
                or rec["drain_s"] > 3
            ):
                print("resource or delivery limit; ending escalation", flush=True)
                break
    finally:
        with lock:
            state["phase"] = None
        stop.set()
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda cap: cap.stop(), capture))
        http.shutdown()
        clip.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", nargs="+", type=int, default=[0, 1, 2, 4, 6, 8])
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--native-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--port", type=int, default=18768)
    parser.add_argument("--cameras", type=int, default=8)
    parser.add_argument("--transport", choices=["tcp", "udp"], default="tcp")
    args = parser.parse_args()
    if not 1 <= args.cameras <= 8 or not all(
        0 <= n <= args.cameras for n in args.tasks
    ):
        parser.error("invalid feed/task count")
    with tempfile.TemporaryDirectory(prefix="nvr8-bench-", dir="/dev/shm") as tmp:
        run(args, Path(tmp))
