"""Exercise camera setup through its public HTTP routes, with isolated device I/O."""

import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import camera_setup
import server

IP = "192.168.51.101"
ADDRESS = "http://" + IP + "/onvif/device_service"
AD = {"address": ADDRESS, "ip": IP, "hardware": "fixture"}
IDENTITY = {"ip": IP, "model": "DS-fixture", "source": "ws_discovery", "manufacturer": "test", "profile": "main"}
PRIVATE = "rtsp://test:private-fixture@" + IP + ":554/live"
STREAM = {"codec": "h264", "transport": "tcp", "width": 1920, "height": 1080}
CHECK = {"address": ADDRESS, "username": "test", "password": "private-fixture"}


def jpeg(intensity):
    out = io.BytesIO()
    Image.new("RGB", (16, 12), (intensity % 256, 0, 0)).save(out, format="JPEG")
    return out.getvalue()


class SetupHttp(unittest.TestCase):
    def setUp(self):
        self.http = server.Server(("127.0.0.1", 0), server.Handler)
        self.http.engine = Mock()
        self.http.engine.add_camera.return_value = {"camera_id": "cam-1"}
        self.thread = threading.Thread(target=self.http.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        self.thread.start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)
        self.discover = self.patched("server.discover", return_value=[AD])
        self.vendor = self.patched("camera_setup.match_vendor_stream", return_value=(PRIVATE, IDENTITY))
        self.probe = self.patched("camera_setup.probe", return_value=STREAM)
        self.inspect = self.patched("camera_setup.inspect_camera")
        self.count = 0

        def new_jpeg(*args, **kwargs):
            self.count += 1
            return jpeg(self.count * 40)

        self.snapshot = self.patched("snapshot_capture.capture_snapshot", side_effect=new_jpeg)

    def patched(self, path, **kwargs):
        p = patch(path, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def post(self, path, body):
        req = Request("http://127.0.0.1:%d/api/camera/%s" % (self.http.server_port, path),
                      headers={"X-Demo": "1", "Content-Type": "application/json"},
                      data=json.dumps(body).encode())
        try:
            response = urlopen(req, timeout=3)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def check(self):
        code, result = self.post("setup/check", CHECK)
        self.assertEqual(code, 200, result)
        return result

    def test_two_steps_fresh_jpeg_private_binding_and_names(self):
        first = self.check()
        token = first["token"]
        self.assertEqual(first["model"], IDENTITY["model"])
        self.assertNotIn("private-fixture", json.dumps(first))
        self.assertNotIn("rtsp", json.dumps(first))
        self.assertGreater(first["expires_in"], 0)
        self.assertLessEqual(first["expires_in"], 120)
        self.assertEqual(base64.b64decode(first["preview"].split(",")[1]), jpeg(40))
        code, refreshed = self.post("setup/refresh", {"token": token, "url": "rtsp://other"})
        self.assertEqual(code, 200)
        self.assertEqual(refreshed["token"], token)
        self.assertEqual(base64.b64decode(refreshed["preview"].split(",")[1]), jpeg(80))
        self.snapshot.assert_called_with(PRIVATE, "tcp", codec="h264", width=1920, height=1080)
        self.probe.assert_called_once_with(PRIVATE, "auto")
        for name in ("  ", "x" * 65, 1, "A\nB"):
            self.assertEqual(self.post("setup/add", {"token": token, "name": name})[0], 400)
        self.http.engine.add_camera.assert_not_called()
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(lambda _: self.post("setup/add", {"token": token,
                                    "name": "  客厅  ", "url": "rtsp://other"}), range(2)))
        self.assertEqual(responses, [(200, {"camera_id": "cam-1"})] * 2)
        self.http.engine.add_camera.assert_called_once_with({"name": "客厅", "url": PRIVATE},
                                                          verified_onvif=IDENTITY, verified_stream=STREAM)
        self.assertEqual(self.post("setup/add", {"token": token, "name": "不同名称"})[0], 400)
        self.assertEqual(self.post("setup/refresh", {"token": token})[0], 400)

    def test_cancel_and_expiry_never_register(self):
        token = self.check()["token"]
        for _ in range(2):
            self.assertEqual(self.post("setup/cancel", {"token": token}), (200, {"ok": True}))
        for route in ("setup/refresh", "setup/add"):
            self.assertEqual(self.post(route, {"token": token, "name": "X"})[0], 400)
        self.http.camera_setup.close()
        self.http.camera_setup = camera_setup.CameraSetup(ttl=.06, capacity=1)
        token = self.check()["token"]
        self.assertEqual(self.post("setup/check", CHECK)[0], 400)
        end = time.monotonic() + 1
        while self.http.camera_setup._drafts and time.monotonic() < end:
            time.sleep(.01)
        self.assertFalse(self.http.camera_setup._drafts)
        self.assertEqual(self.post("setup/add", {"token": token, "name": "X"})[0], 400)
        self.http.engine.add_camera.assert_not_called()

    def test_reject_unseen_or_expired_ad_before_sending_credentials(self):
        self.http.discovered = {ADDRESS: AD}
        self.http.discovered_at = time.monotonic() - 46
        self.discover.return_value = []
        for supplied in (ADDRESS, IP, "http://" + IP + ":999/control", {}):
            code, _ = self.post("setup/check", dict(CHECK, address=supplied, model="DS-fixture"))
            self.assertEqual(code, 400)
        self.vendor.assert_not_called()
        self.inspect.assert_not_called()
        self.probe.assert_not_called()
        self.http.engine.log.record.assert_not_called()

    def test_standard_onvif_uses_only_advertised_address_and_safe_profiles(self):
        self.vendor.return_value = None
        self.inspect.return_value.public.return_value = {
            "ip": IP, "manufacturer": "Other", "model": "fixture",
            "profiles": [{"id": "h265", "codec": "HEVC", "width": 4096, "height": 2048},
                         {"id": "h264", "codec": "H.264", "width": 1024, "height": 512}]}
        self.inspect.return_value.stream_url.return_value = PRIVATE
        code, data = self.post("setup/check", dict(CHECK, address=IP, model="fake",
                                                 profile_id="h265", discovered=False, url="rtsp://other"))
        self.assertEqual((code, data["source"], data["profile"], data["model"]),
                         (200, "onvif_media", "h264", "fixture"))
        self.inspect.assert_called_once_with(ADDRESS, CHECK["username"], CHECK["password"])
        self.inspect.return_value.stream_url.assert_called_once_with("h264")
        self.http.engine.add_camera.assert_not_called()

    def test_concurrent_checks_share_one_capture_and_receive_independent_drafts(self):
        self.http.camera_setup.capacity = 2
        entered, release = threading.Event(), threading.Event()

        def wait_jpeg(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(timeout=2))
            return jpeg(1)

        self.snapshot.side_effect = wait_jpeg
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.post, "setup/check", CHECK)
            self.assertTrue(entered.wait(timeout=1))
            waiting = threading.Event()
            result_method = camera_setup.Future.result

            def observe_wait(future):
                waiting.set()
                return result_method(future)

            with patch.object(camera_setup.Future, "result", observe_wait):
                second = pool.submit(self.post, "setup/check", CHECK)
                self.assertTrue(waiting.wait(timeout=1))
                # Both in-flight reservations count toward the same draft cap.
                self.assertEqual(self.post("setup/check", CHECK)[0], 400)
                release.set()
            code_a, window_a = first.result()
            code_b, window_b = second.result()
        self.assertEqual((code_a, code_b), (200, 200))
        self.assertNotEqual(window_a["token"], window_b["token"])
        self.assertEqual(window_a["preview"], window_b["preview"])
        self.snapshot.assert_called_once()
        self.probe.assert_called_once()
        self.assertEqual(self.post("setup/check", CHECK)[0], 400)
        self.assertEqual(self.post("setup/cancel", {"token": window_a["token"]})[0], 200)
        self.assertEqual(self.post("setup/refresh", {"token": window_a["token"]})[0], 400)
        self.snapshot.side_effect = lambda *a, **kw: jpeg(90)
        code, refreshed = self.post("setup/refresh", {"token": window_b["token"]})
        self.assertEqual(code, 200)
        self.assertNotEqual(refreshed["preview"], window_b["preview"])
        form = {"token": window_b["token"], "name": "独立窗口"}
        for _ in range(2):
            self.assertEqual(self.post("setup/add", form), (200, {"camera_id": "cam-1"}))
        self.http.engine.add_camera.assert_called_once()

    def test_invalid_jpeg_and_query_do_not_create_draft_or_log_secrets(self):
        self.snapshot.side_effect = lambda *a, **kw: b"invalid"
        self.assertEqual(self.post("setup/check", CHECK)[0], 400)
        self.assertFalse(self.http.camera_setup._drafts)
        self.assertEqual(self.post("setup/check?token=secret", CHECK)[0], 400)
        self.http.engine.log.record.assert_not_called()

    def test_legacy_inspect_and_add(self):
        code, info = self.post("onvif/inspect", dict(CHECK, discovered=True))
        self.assertEqual((code, info["profiles"]), (200, []))
        self.probe.assert_not_called()
        self.assertEqual(self.post("onvif/add", dict(CHECK, discovered=True, name="保留接口"))[0], 200)
        self.http.engine.add_camera.assert_called_once()
        self.snapshot.assert_not_called()


if __name__ == "__main__":
    unittest.main()
