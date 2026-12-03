"""Offline protocol tests: synthesize discovery packets and run simulated SOAP over loopback."""

import hashlib
import http.client
import ipaddress
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import parse_http_list, parse_keqv_list

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import onvif_camera as onvif  # noqa: E402
from onvif_test_camera import Handler, ThreadingHTTPServer  # noqa: E402

IP = "192.168.50.101"
NETS = [("test", ipaddress.IPv4Interface("192.168.50.5/24"))]
TEST_PASS = "fixture@password/42"


class CameraProtocol(unittest.TestCase):
    def run_device(self, ns, stream=None, password=TEST_PASS, handler=Handler):
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            port = server.server_port
            server.origin = f"http://{IP}:{port}"
            server.stream = stream or f"rtsp://{IP}:8554/stream?channel=1"
            server.width = 1280
            server.height = 720
            server.media_ns = ns
            server.username = "test-user"
            server.password = TEST_PASS
            threading.Thread(target=server.serve_forever, daemon=True).start()
            local = http.client.HTTPConnection
            visited = []

            def connection(host, port, timeout):
                self.assertEqual(host, IP)
                visited.append(host)
                return local("127.0.0.1", port, timeout=timeout)

            try:
                with (
                    patch.object(onvif, "_interfaces", return_value=NETS),
                    patch.object(onvif.http.client, "HTTPConnection", connection),
                ):
                    return onvif.inspect_camera(
                        server.origin, server.username, password
                    ), visited
            finally:
                server.shutdown()

    def test_media1_and_media2_streams_and_public_projection(self):
        for ns in (onvif.MEDIA, onvif.MEDIA2):
            with self.subTest(namespace=ns):
                result, visited = self.run_device(ns)
                data = result.public()
                self.assertEqual(len(visited), 5)
                self.assertEqual(data["manufacturer"], "ONVIF Test Fixture")
                self.assertEqual(
                    data["profiles"][0],
                    {
                        "id": "p1",
                        "name": "测试主码流",
                        "codec": "H264",
                        "width": 1280,
                        "height": 720,
                    },
                )
                self.assertNotIn("rtsp://", json.dumps(data))
                self.assertNotIn("password", json.dumps(data))
                self.assertNotIn("test-user", json.dumps(data))
                self.assertNotIn("password", repr(result))
                self.assertEqual(
                    result.stream_url("p1"),
                    "rtsp://test-user:fixture%40password%2F42@"
                    + IP
                    + ":8554/stream?channel=1",
                )

    def test_refuses_foreign_media(self):
        with self.assertRaises(onvif.OnvifError):
            self.run_device(onvif.MEDIA, stream="rtsp://8.8.8.8/live")

    def test_denial_is_not_leaky(self):
        with self.assertRaisesRegex(onvif.OnvifError, "SOAP Fault") as error:
            self.run_device(onvif.MEDIA, password="wrong-fixture-only")
        self.assertNotIn("fixture", str(error.exception))

    def test_never_follows_redirect(self):
        class Redirect(Handler):
            def do_POST(self):
                self.send_response(302)
                self.send_header(
                    "Location", "http://different.invalid/onvif/device_service"
                )
                self.send_header("Content-Length", "0")
                self.end_headers()

        with self.assertRaisesRegex(onvif.OnvifError, "重定向"):
            self.run_device(onvif.MEDIA, handler=Redirect)

    def test_discovery_and_target_constraints(self):
        mid = "urn:uuid:fixture"
        xml = (
            f'<s:Envelope xmlns:s="{onvif.SOAP}" xmlns:a="{onvif.ADDRESS}" xmlns:d="{onvif.DISCOVERY}">'
            f"<s:Header><a:RelatesTo>{mid}</a:RelatesTo></s:Header><s:Body><d:ProbeMatches><d:ProbeMatch>"
            f"<d:XAddrs>http://203.0.113.1/foo http://{IP}/onvif/device_service</d:XAddrs>"
            "<d:Scopes>onvif://www.onvif.org/name/Test%20Camera</d:Scopes></d:ProbeMatch></d:ProbeMatches></s:Body></s:Envelope>"
        ).encode()
        self.assertEqual(
            [v["name"] for v in onvif._matches(xml, IP, mid, NETS)], ["Test Camera"]
        )
        self.assertEqual(onvif._matches(xml, IP, "different", NETS), [])
        for target in [
            "127.0.0.1",
            "192.168.50.5",
            "192.168.51.4",
            "example.invalid",
            "http://u:p@" + IP,
            "http://" + IP + "/?token=a",
        ]:
            with self.subTest(target=target), self.assertRaises(onvif.OnvifError):
                onvif._endpoint(target, NETS)

    def test_http_digest_vector_and_clock(self):
        headers = onvif._digest_header(
            'Digest realm="cam",nonce="xyz",algorithm=MD5,qop="auth"',
            "/onvif/device_service",
            "tester",
            "known",
            1,
        )
        fields = parse_keqv_list(parse_http_list(headers[7:]))

        def h(s):
            return hashlib.md5(s.encode()).hexdigest()

        target = h(
            h("tester:cam:known")
            + ":xyz:00000001:"
            + fields["cnonce"]
            + ":auth:"
            + h("POST:/onvif/device_service")
        )
        self.assertEqual(fields["response"], target)
        self.assertNotIn("known", headers)
        utc = onvif.ET.fromstring(
            "<r><UTCDateTime><Date><Year>1970</Year><Month>2</Month><Day>14</Day></Date><Time><Hour>23</Hour><Minute>35</Minute><Second>55</Second></Time></UTCDateTime></r>"
        )
        client = onvif._Client("test", "demo", 1)
        with patch.object(client, "call", return_value=utc):
            onvif._clock(client, "unused")
        header = onvif.ET.Element("Header")
        client._security(header)
        self.assertRegex(
            onvif._text(header, ".//{*}Created"), r"^1970-02-14T23:35:5[56]Z$"
        )


if __name__ == "__main__":
    unittest.main()
