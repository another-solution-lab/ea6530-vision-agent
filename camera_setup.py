"""Resolve an IPC and hold a verified stream in memory until a user confirms its name."""

import base64
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import secrets
import threading
import time

from PIL import Image

from camera_registry import probe
from onvif_camera import inspect_camera
from transport_auto import StreamAuthenticationError
from vendor_rtsp import match_vendor_stream


@dataclass(repr=False)
class VerifiedCamera:
    url: str
    identity: dict
    stream: dict

    def snapshot(self):
        from snapshot_capture import capture_snapshot

        data = capture_snapshot(self.url, self.stream["transport"], codec=self.stream["codec"],
                                width=self.stream["width"], height=self.stream["height"])
        if not isinstance(data, bytes) or not 4 <= len(data) <= 2 * 1024 * 1024:
            raise ValueError("未取得有效的摄像头画面")
        try:
            with Image.open(io.BytesIO(data)) as image:
                if image.format != "JPEG" or not data.endswith(b"\xff\xd9"):
                    raise ValueError()
                image.verify()
        except (OSError, ValueError):
            raise ValueError("未取得有效的摄像头 JPEG 画面") from None
        return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def resolve_camera(body, advertised=None, *, verify=True):
    """Use a server-observed advertisement or the legacy explicit ONVIF endpoint."""
    username, password = body.get("username", ""), body.get("password", "")
    address = advertised["address"] if advertised is not None else body.get("address", "")
    if advertised is not None:
        vendor = match_vendor_stream(advertised, username, password)
        if vendor is not None:
            url, identity = vendor
            public = dict(identity, address=address, profiles=[])
            verified = VerifiedCamera(url, identity, probe(url, "auto")) if verify else None
            return public, verified

    device = inspect_camera(address, username, password)
    info = device.public()
    if not verify:
        return info, None
    h264 = {"H264", "H.264", "AVC"}
    supported = h264 | {"H265", "H.265", "HEVC"}
    profiles = [p for p in info["profiles"] if str(p["codec"]).upper() in supported]
    if body.get("profile_id"):
        profiles = [p for p in profiles if p["id"] == body["profile_id"]]
    if not profiles:
        raise ValueError("设备未提供可接入的 H.264 或 H.265 视频配置")
    profiles.sort(key=lambda p: (str(p["codec"]).upper() in h264,
                                 (p.get("width") or 0) * (p.get("height") or 0)), reverse=True)
    for profile in profiles[:3]:
        try:
            url = device.stream_url(profile["id"])
            stream = probe(url, "auto")
        except StreamAuthenticationError:
            raise
        except ValueError:
            continue
        identity = {k: info.get(k, "") for k in ("ip", "manufacturer", "model", "firmware")}
        identity.update(profile=profile["id"], source="onvif_media")
        return info, VerifiedCamera(url, identity, stream)
    raise ValueError("已识别设备，但未收到可用视频。请核对账号的实时预览权限和相机编码设置。")


@dataclass(repr=False)
class _Draft:
    camera: VerifiedCamera
    expires: float
    lock: threading.Lock = field(default_factory=threading.Lock)
    committed: dict = None
    name: str = ""


class CameraSetup:
    def __init__(self, *, ttl=120, capacity=24, parallel=4):
        self.ttl = ttl
        self.capacity = capacity
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(parallel)
        self._drafts = {}
        self._checks = {}
        self._reservations = set()
        self._salt = secrets.token_bytes(32)
        self._closed = False
        self._timer = None

    @contextmanager
    def _network_slot(self):
        if not self._slots.acquire(blocking=False):
            raise ValueError("正在核验其他摄像头，请稍后重试")
        try:
            yield
        finally:
            self._slots.release()

    def _schedule_expiry(self):
        # Called under _lock. One timer handles every draft and forgets private URLs
        # even when the browser is closed without sending a cancel request.
        if self._timer is None and self._drafts and not self._closed:
            delay = min(draft.expires for draft in self._drafts.values()) - time.monotonic()
            self._timer = threading.Timer(max(0, delay), self._expire)
            self._timer.daemon = True
            self._timer.start()

    def _expire(self):
        with self._lock:
            self._timer = None
            now = time.monotonic()
            self._drafts = {t: d for t, d in self._drafts.items() if d.expires > now}
            self._schedule_expiry()

    def close(self):
        with self._lock:
            self._closed = True
            self._drafts.clear()
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

    @staticmethod
    def _response(token, draft, preview):
        camera = draft.camera
        return dict(camera.identity, **camera.stream, token=token, preview=preview,
                    expires_in=max(0, math.ceil(draft.expires - time.monotonic())))

    def check(self, advertised, body):
        # Only identical requests that overlap share the network operation. Keep no
        # plaintext credential key or reusable successful-password cache.
        credentials = {k: body.get(k, "") for k in ("username", "password")}
        if any(not isinstance(v, str) or len(v) > 256 for v in credentials.values()):
            raise ValueError("摄像头凭据格式无效")
        identity = getattr(advertised, "observed", advertised)
        encoded = json.dumps([identity, credentials], ensure_ascii=False, sort_keys=True).encode()
        key = hashlib.blake2b(encoded, key=self._salt, digest_size=32).digest()
        token = secrets.token_urlsafe(32)
        with self._lock:
            if self._closed or len(self._drafts) + len(self._reservations) >= self.capacity:
                raise ValueError("待添加的摄像头已达上限，请完成或取消现有预览")
            self._reservations.add(token)
            future = self._checks.get(key)
            owner = future is None
            if owner:
                future = self._checks[key] = Future()
        try:
            if owner:
                try:
                    with self._network_slot():
                        _, camera = resolve_camera(credentials, advertised)
                        preview = camera.snapshot()
                    future.set_result((camera, preview))
                except Exception as exc:
                    future.set_exception(exc)
                    raise
            else:
                camera, preview = future.result()

            # Each browser receives its own draft. Cancel or commit can only
            # change that draft, even if its initial frame was acquired jointly.
            with self._lock:
                if self._closed:
                    raise ValueError("摄像头核验已结束")
                draft = _Draft(camera, time.monotonic() + self.ttl)
                self._drafts[token] = draft
                self._reservations.remove(token)
                self._schedule_expiry()
                return self._response(token, draft, preview)
        finally:
            with self._lock:
                self._reservations.discard(token)
                if owner:
                    self._checks.pop(key, None)

    def _lookup(self, token):
        if isinstance(token, str) and len(token) == 43:
            with self._lock:
                draft = self._drafts.get(token)
                if draft is not None and draft.expires > time.monotonic():
                    return draft
        raise ValueError("预览已取消或过期，请重新核验摄像头")

    def refresh(self, token):
        draft = self._lookup(token)
        with draft.lock:
            self._lookup(token)
            if draft.committed is not None:
                raise ValueError("摄像头已添加")
            with self._network_slot():
                preview = draft.camera.snapshot()
            self._lookup(token)
            return self._response(token, draft, preview)

    def add(self, token, name, register):
        if not isinstance(name, str):
            raise ValueError("请输入摄像头名称")
        name = name.strip()
        if not name or len(name) > 64 or any(ord(c) < 32 or ord(c) == 127 for c in name):
            raise ValueError("请输入 1 至 64 个字符的摄像头名称")
        draft = self._lookup(token)
        with draft.lock:
            self._lookup(token)
            if draft.committed is not None:
                if draft.name != name:
                    raise ValueError("此预览已用于添加摄像头")
                return draft.committed
            camera = draft.camera
            result = register({"name": name, "url": camera.url}, verified_onvif=camera.identity,
                              verified_stream=camera.stream)
            draft.camera = None
            draft.name = name
            draft.committed = result
            return result

    def cancel(self, token):
        if isinstance(token, str) and len(token) == 43:
            with self._lock:
                draft = self._drafts.get(token)
            if draft is not None:
                with draft.lock, self._lock:
                    if draft.committed is None:
                        self._drafts.pop(token, None)
        return {"ok": True}
