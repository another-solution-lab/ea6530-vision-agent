"""LAN web server for the EA6530 event demo."""

import argparse
import io
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

# Small embedding matrices do not benefit from a BLAS thread per CPU. Set these
# before NumPy can be imported by any application module; explicit operator
# configuration still takes precedence. Native NPU inference stays on the NPU.
for _thread_setting in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_thread_setting,'1')

from PIL import Image
from camera_registry import probe
from camera_setup import CameraSetup, resolve_camera
from onvif_camera import discover
from event_storage import browse_directories
from event_workbench import ROOT, Workbench


RELEASE = {"version": "Tops Agent 2026-12-03", "producer": "Tops Agent Team"}


def connect_onvif(server, body, *, add):
    advertised = server.discovered_device(body.get("address")) if body.get("discovered") is True else None
    public, camera = resolve_camera(body, advertised, verify=add)
    if not add:
        return public
    name = body.get("name") or camera.identity.get("model") or camera.identity["ip"]
    return server.engine.add_camera({"name": name, "url": camera.url},
                                    verified_onvif=camera.identity, verified_stream=camera.stream)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "EA6530Demo"

    def log_message(self, *args):
        pass

    def headers_for(self, status, mime, length=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if length is not None:
            self.send_header("Content-Length", str(length))

    def reply(self, code, data):
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.headers_for(code, "application/json; charset=utf-8", len(payload))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def serve_file(self, path):
        with path.open("rb") as stream:
            return self.serve_stream(stream, path.name)

    def serve_stream(self, stream, name):
        size = os.fstat(stream.fileno()).st_size
        rg = self.headers.get("Range")
        start, end = 0, size - 1
        if rg:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", rg)
            if not match or not any(match.groups()):
                return self.reply(416, {"error": "范围无效"})
            a, b = match.groups()
            start = int(a) if a else max(0, size - int(b))
            end = min(int(b), size - 1) if a and b else size - 1
            if not 0 <= start <= end < size:
                return self.reply(416, {"error": "超出文件范围"})
        self.headers_for(
            206 if rg else 200,
            mimetypes.guess_type(name)[0] or "application/octet-stream",
            end - start + 1,
        )
        self.send_header("Accept-Ranges", "bytes")
        if rg:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        stream.seek(start)
        remaining = end - start + 1
        while remaining:
            chunk = stream.read(min(262144, remaining))
            if not chunk:
                break
            self.wfile.write(chunk)
            remaining -= len(chunk)

    def media_bytes(self, data, mime):
        self.headers_for(200, mime, len(data))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        p = urlsplit(self.path).path
        eng = self.server.engine
        try:
            if eng is None and p not in ("/", "/app.js", "/live-grid.js", "/style.css"):
                if p == "/api/status":
                    return self.reply(200, self.server.startup_status())
                return self.reply(503, {"error": self.server.startup_status()["startup"]["message"]})
            if p == "/api/status":
                return self.reply(200, eng.status())
            if p == "/api/settings":
                return self.reply(200, {"release": RELEASE, "storage": eng.store.storage_settings()})
            if m := re.fullmatch(r"/api/event/(\d+)", p):
                return self.reply(200, eng.store.detail(int(m[1])))
            if p == "/api/live":
                return self.reply(200, eng.live_streams())
            if p == "/api/alerts":
                q = parse_qs(urlsplit(self.path).query)
                if q.get("order", [""])[0] == "time":
                    fields = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
                    if "after_id" in fields or any(len(fields[k]) != 1 for k in
                            ("order", "limit", "before_time", "before_id") if k in fields):
                        return self.reply(400, {"error": "告警历史翻页参数无效"})
                    opts = {k: fields[k][0] for k in ("limit", "before_time", "before_id") if k in fields}
                    try:
                        history = eng.store.alert_history(**opts)
                    except (ValueError, OverflowError):
                        return self.reply(400, {"error": "告警历史翻页参数无效"})
                    return self.reply(200, history)
                cursor = int(q["after_id"][0]) if "after_id" in q else None
                size = min(100, max(1, int(q.get("limit", ["100"])[0])))
                return self.reply(200, {"items": eng.store.list_alerts(after_id=cursor, limit=size)})
            if m := re.fullmatch(r"/api/search/ranking/([a-f0-9]{32})", p):
                try:
                    return self.reply(200, eng.ranker.status(m[1]))
                except KeyError:
                    return self.reply(404, {"error": "排序会话已结束"})
            if p == "/api/logs":
                q = parse_qs(urlsplit(self.path).query)
                opts = {
                    key: q[key][0]
                    for key in ("kind", "camera_id", "before", "after", "limit")
                    if key in q
                }
                return self.reply(200, {"items": eng.log.recent(**opts)})
            if m := re.fullmatch(
                r"/api/camera/([\w-]+)/live/([a-fA-F0-9]+)/(init\.mp4|(\d+)\.m4s)", p
            ):
                fragment = int(m[4]) if m[4] else None
                return self.media_bytes(
                    eng.live_segment(m[1], m[2], fragment), "video/mp4"
                )
            if m := re.fullmatch(r"/api/camera/([\w-]+)/preview\.jpg", p):
                return self.media_bytes(eng.preview(m[1]), "image/jpeg")
            if p in ("/", "/app.js", "/live-grid.js", "/style.css"):
                file = ROOT / "web" / (p[1:] or "index.html")
            elif m := re.fullmatch(r"/media/events/([^/]+)/([^/]+)", p):
                with eng.store.open_media_file(m[1], m[2]) as stream:
                    return self.serve_stream(stream, m[2])
            else:
                raise FileNotFoundError
            if not file.is_file():
                raise FileNotFoundError
            self.serve_file(file)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except (FileNotFoundError, ValueError, KeyError):
            self.reply(404, {"error": "未找到内容"})

    def body(self, limit):
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= limit:
            raise ValueError("请求大小超出范围")
        data = self.rfile.read(size)
        if len(data) != size:
            raise ValueError("上传中断")
        return data

    def do_POST(self):
        eng = self.server.engine
        url = urlsplit(self.path)
        origin = self.headers.get("Origin")
        if (
            origin and urlsplit(origin).netloc != self.headers.get("Host")
        ) or self.headers.get("X-Demo") != "1":
            self.close_connection = True
            return self.reply(403, {"error": "请从本机工作台提交"})
        if eng is None:
            self.close_connection = True
            return self.reply(503, {"error": self.server.startup_status()["startup"]["message"]})
        try:
            route = url.path
            if route == "/api/upload-image":
                options = parse_qs(url.query, keep_blank_values=True)
                data = self.body(12 * 1024**2)
                with Image.open(io.BytesIO(data)) as img:
                    if img.width * img.height > 25_000_000:
                        raise ValueError("图片超过 2500 万像素")
                    img.verify()
                result = eng.search(
                    image=data,
                    camera_id=(options.get("camera_id") or [""])[0],
                    **{k: options[k][0] for k in ("start_ts", "end_ts", "event_type") if k in options},
                )
            else:
                b = json.loads(self.body(32768))
                if not isinstance(b, dict):
                    raise ValueError("需要 JSON 对象")
                cid = b.get("camera_id", "")
                if route == "/api/settings":
                    storage = eng.store.set_media_path(b.get("media_path"), selection_id=b.get("selection_id"))
                    result = {"release": RELEASE, "storage": storage}
                elif route == "/api/settings/directories":
                    result = browse_directories(b.get("path"), after=b.get("after"))
                elif route == "/api/camera/onvif/discover":
                    result = {"devices": self.server.scan_devices()}
                elif route in ("/api/camera/onvif/inspect", "/api/camera/onvif/add"):
                    result = connect_onvif(self.server, b, add=route.endswith("/add"))
                elif route.startswith("/api/camera/setup/"):
                    if url.query:
                        raise ValueError("请通过请求正文提交摄像头设置")
                    setup = self.server.camera_setup
                    if route == "/api/camera/setup/check":
                        advertised = self.server.discovered_device(b.get("address"))
                        result = setup.check(advertised, b)
                    elif route == "/api/camera/setup/refresh":
                        result = setup.refresh(b.get("token"))
                    elif route == "/api/camera/setup/add":
                        result = setup.add(b.get("token"), b.get("name"), eng.add_camera)
                    elif route == "/api/camera/setup/cancel":
                        result = setup.cancel(b.get("token"))
                    else:
                        return self.reply(404, {"error": "没有此操作"})
                elif route == "/api/camera/probe":
                    meta = probe(b.get("url"), "auto")
                    result = dict(meta, ok=True, probe=meta)
                elif route == "/api/cameras":
                    result = eng.add_camera(b)
                elif route in ("/api/camera/start", "/api/camera/stop"):
                    start = route.endswith("/start")
                    result = eng.enable_camera(cid, start)
                elif route == "/api/camera/delete":
                    result = eng.delete_camera(cid)
                elif route == "/api/camera/detection":
                    if not isinstance(b.get("active"), bool):
                        raise ValueError("事件检测开关无效")
                    result = eng.set_detection(cid, b["active"])
                elif route == "/api/task":
                    result = eng.task(b)
                elif route == "/api/task/toggle":
                    if not isinstance(b.get("active"), bool):
                        raise ValueError("任务开关无效")
                    result = eng.toggle_task(cid, b["active"])
                elif route == "/api/task/delete":
                    result = eng.delete_task(cid)
                elif m := re.fullmatch(
                    r"/api/search/ranking/([a-f0-9]{32})/more", route
                ):
                    if (
                        "after" not in b
                        or set(b) - {"after", "retry"}
                        or type(b["after"]) is not int
                        or not 0 <= b["after"] < 2**63
                        or type(b.get("retry", False)) is not bool
                    ):
                        return self.reply(
                            400, {"error": "需要有效的批次结束位置 after"}
                        )
                    try:
                        result = (
                            eng.ranker.more(m[1], b["after"], retry=True)
                            if b.get("retry")
                            else eng.ranker.more(m[1], b["after"])
                        )
                    except KeyError:
                        return self.reply(404, {"error": "筛选会话已结束，请重新搜索"})
                    except RuntimeError as exc:
                        return self.reply(409, {"error": str(exc)})
                elif m := re.fullmatch(
                    r"/api/search/ranking/([a-f0-9]{32})/cancel", route
                ):
                    try:
                        result = eng.ranker.cancel(m[1])
                    except KeyError:
                        return self.reply(404, {"error": "排序会话已结束"})
                elif m := re.fullmatch(r"/api/search/ranking/([a-f0-9]{32})/(deep|deep/cancel|pause)", route):
                    try:
                        if m[2] == 'deep':result = eng.deep_search(m[1], b.get('after'))
                        elif m[2] == 'deep/cancel':result = eng.ranker.cancel_deep_source(m[1])
                        else:result = eng.ranker.pause(m[1])
                    except KeyError:
                        return self.reply(404, {"error":"本次搜索已过期，请重新搜索。"})
                    except RuntimeError as exc:
                        return self.reply(409, {"error":str(exc)})
                elif route == "/api/search":
                    result = eng.search(text=b.get("text",""), camera_id=cid,
                                        **{k:b[k] for k in ("start_ts","end_ts","event_type") if k in b})
                else:
                    return self.reply(404, {"error": "没有此操作"})
            self.reply(200, result)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.close_connection = True
            msg = str(exc)[:250]
            if "rtsp://" in msg.lower() or "rtsps://" in msg.lower():
                msg = "摄像头请求失败"
            if url.path in (
                "/api/search",
                "/api/upload-image",
                "/api/task",
                "/api/task/toggle",
                "/api/task/delete",
                "/api/camera/probe",
                "/api/camera/delete",
                "/api/camera/detection",
            ):
                kind = (
                    "query"
                    if url.path in ("/api/search", "/api/upload-image")
                    else "camera" if url.path.startswith("/api/camera/") else "task"
                )
                eng.log.record(kind, "", "操作未完成", error=msg)
            self.reply(400, {"error": msg})


class Server(ThreadingHTTPServer):
    daemon_threads = True

    request_queue_size = 64

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.discovery_lock = threading.Lock()
        self.discovered = {}
        self.discovered_at = -float("inf")
        self.camera_setup = CameraSetup()
        self.engine = None
        self.startup_failed = False

    def startup_status(self):
        return {"startup": {"state": "failed" if self.startup_failed else "starting",
                "message": "设备启动未完成，请联系维护人员查看日志。" if self.startup_failed else
                "设备正在准备本地模型，完成后自动恢复视频、搜索和检测任务。"},
                "cameras": [], "tasks": [], "events": [],
                "capacity": {"cameras": 8, "tasks": 4}}

    def server_close(self):
        if hasattr(self, "camera_setup"):
            self.camera_setup.close()
        super().server_close()

    def scan_devices(self):
        # A burst of clients opening the dialog shares one multicast probe.
        with self.discovery_lock:
            if time.monotonic() - self.discovered_at >= 2:
                self.discovered = {item["address"]: item for item in discover()}
                self.discovered_at = time.monotonic()
            return list(self.discovered.values())

    def discovered_device(self, address):
        if not isinstance(address, str) or not address.strip() or len(address) > 2048:
            raise ValueError("请选择本次搜索发现的设备")
        address = address.strip()

        def select(devices):
            same_ip = []
            for row in devices:
                if row["address"] == address:
                    return row
                if row.get("ip") == address:
                    same_ip.append(row)
            if len(same_ip) > 1:
                raise ValueError("同一地址报告了多个设备服务，请重新搜索并选择具体设备")
            return same_ip[0] if same_ip else None

        with self.discovery_lock:
            if time.monotonic() - self.discovered_at <= 45:
                device = select(self.discovered.values())
                if device is not None:
                    return device
        device = select(self.scan_devices())
        if device is not None:
            return device
        raise ValueError("设备未响应本次发现，请重新搜索摄像头")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument(
        "--data", default=os.environ.get("EA_EVENT_DATA", ROOT / "data" / "events-v2")
    )
    args = ap.parse_args()
    server = Server((args.host, args.port), Handler)
    stopping = threading.Event()

    def initialize():
        try:
            engine = Workbench(args.data, os.getenv("EA_CAMERA_PRIVATE"))
            if stopping.is_set():
                engine.close()
            else:
                server.engine = engine
        except Exception:
            server.startup_failed = True
            logging.exception("设备初始化失败")

    initializer = threading.Thread(target=initialize, name="device-startup", daemon=True)
    initializer.start()

    def quit_server(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, quit_server)
    try:
        server.serve_forever()
    finally:
        stopping.set()
        initializer.join(2)
        if server.engine is not None:
            server.engine.close()
        server.server_close()
