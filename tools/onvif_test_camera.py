#!/usr/bin/env python3
"""Manual LAN test fixture. Exposes the supplied RTSP input via a simulated ONVIF camera."""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import os
from pathlib import Path
import socket
import sys
import threading
from urllib.parse import urlsplit
import uuid
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onvif_camera import (
    SOAP,
    DEVICE,
    MEDIA,
    MEDIA2,
    SCHEMA,
    WSSE,
    DISCOVERY,
    ADDRESS,
    _sub,
    _tag,
    _text,
    _xml,
)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def authorized(self, doc):
        token = doc.find(".//" + _tag(WSSE, "UsernameToken"))
        if token is None or _text(token, "{*}Username") != self.server.username:
            return False
        try:
            nonce = base64.b64decode(_text(token, "{*}Nonce"), validate=True)
            created = _text(token, "{*}Created")
            digest = base64.b64encode(
                hashlib.sha1(
                    nonce + created.encode() + self.server.password.encode()
                ).digest()
            ).decode()
            return hmac.compare_digest(digest, _text(token, "{*}Password"))
        except ValueError:
            return False

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if (
                size < 1
                or size > 32768
                or self.path not in ("/onvif/device_service", "/onvif/media")
            ):
                self.send_error(400)
                return
            doc = _xml(self.rfile.read(size))
            cmd = doc.find("./" + _tag(SOAP, "Body") + "/*")
            ns, op = cmd.tag[1:].split("}", 1)
            env = ET.Element(_tag(SOAP, "Envelope"))
            body = _sub(env, SOAP, "Body")
            if op != "GetSystemDateAndTime" and not self.authorized(doc):
                f = _sub(body, SOAP, "Fault")
                _sub(_sub(f, SOAP, "Code"), SOAP, "Value", "ter:NotAuthorized")
            else:
                self.respond(_sub(body, ns, op + "Response"), cmd, ns, op)
            data = ET.tostring(env, encoding="utf-8", xml_declaration=True)
            self.send_response(200)
            self.send_header("Content-Type", "application/soap+xml")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (ValueError, TypeError, AttributeError):
            self.send_error(400)

    def respond(self, out, cmd, ns, op):
        media = self.server.media_ns
        if op == "GetSystemDateAndTime":
            utc = _sub(_sub(out, DEVICE, "SystemDateAndTime"), SCHEMA, "UTCDateTime")
            now = datetime.now(timezone.utc)
            for group, entries in (
                ("Date", ("Year", "Month", "Day")),
                ("Time", ("Hour", "Minute", "Second")),
            ):
                node = _sub(utc, SCHEMA, group)
                for field in entries:
                    _sub(node, SCHEMA, field, getattr(now, field.lower()))
        elif op == "GetDeviceInformation":
            for key, val in (
                ("Manufacturer", "ONVIF Test Fixture"),
                (
                    "Model",
                    "LAN Media " + ("2" if media == MEDIA2 else "1") + " Simulator",
                ),
                ("FirmwareVersion", "fixture-1"),
            ):
                _sub(out, DEVICE, key, val)
        elif op == "GetServices":
            svc = _sub(out, DEVICE, "Service")
            _sub(svc, DEVICE, "Namespace", media)
            _sub(svc, DEVICE, "XAddr", self.server.origin + "/onvif/media")
        elif op == "GetCapabilities":
            caps = _sub(out, DEVICE, "Capabilities")
            _sub(
                _sub(caps, SCHEMA, "Media"),
                SCHEMA,
                "XAddr",
                self.server.origin + "/onvif/media",
            )
        elif op == "GetProfiles" and ns == media:
            profile = _sub(out, media, "Profiles")
            profile.set("token", "main")
            _sub(profile, SCHEMA, "Name", "测试主码流")
            cfg = (
                _sub(profile, SCHEMA, "VideoEncoderConfiguration")
                if media == MEDIA
                else _sub(_sub(profile, media, "Configurations"), media, "VideoEncoder")
            )
            _sub(cfg, SCHEMA, "Encoding", "H264")
            res = _sub(cfg, SCHEMA, "Resolution")
            _sub(res, SCHEMA, "Width", self.server.width)
            _sub(res, SCHEMA, "Height", self.server.height)
        elif (
            op == "GetStreamUri"
            and ns == media
            and _text(cmd, "{*}ProfileToken") == "main"
        ):
            container = _sub(out, media, "MediaUri") if media == MEDIA else out
            _sub(
                container,
                SCHEMA if media == MEDIA else media,
                "Uri",
                self.server.stream,
            )
        else:
            raise ValueError("unsupported")


def serve_discovery(httpd):
    group = "239.255.255.250"
    bind = httpd.server_address[0]
    urn = "urn:uuid:" + str(uuid.uuid4())
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("", 3702))
        sock.setsockopt(
            socket.IPPROTO_IP,
            socket.IP_ADD_MEMBERSHIP,
            socket.inet_aton(group) + socket.inet_aton(bind),
        )
        while True:
            data, peer = sock.recvfrom(32768)
            try:
                req = _xml(data)
                mid = _text(req, ".//{*}MessageID")
                if not mid or req.find(".//" + _tag(DISCOVERY, "Probe")) is None:
                    continue
                env = ET.Element(_tag(SOAP, "Envelope"))
                head = _sub(env, SOAP, "Header")
                _sub(head, ADDRESS, "Action", DISCOVERY + "/ProbeMatches")
                _sub(head, ADDRESS, "RelatesTo", mid)
                match = _sub(
                    _sub(_sub(env, SOAP, "Body"), DISCOVERY, "ProbeMatches"),
                    DISCOVERY,
                    "ProbeMatch",
                )
                _sub(_sub(match, ADDRESS, "EndpointReference"), ADDRESS, "Address", urn)
                _sub(
                    match,
                    DISCOVERY,
                    "Scopes",
                    "onvif://www.onvif.org/name/QA-Fixture onvif://www.onvif.org/hardware/ONVIF-Simulator",
                )
                _sub(match, DISCOVERY, "XAddrs", httpd.origin + "/onvif/device_service")
                sock.sendto(ET.tostring(env, encoding="utf-8"), peer)
            except (ValueError, OSError):
                continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--stream", required=True)
    parser.add_argument("--media", choices=("1", "2"), default="1")
    parser.add_argument("--discovery", action="store_true")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    args = parser.parse_args()
    src = urlsplit(args.stream)
    addr = ipaddress.IPv4Address(args.bind)
    if (
        addr.is_unspecified
        or src.scheme not in ("rtsp", "rtsps")
        or src.hostname != str(addr)
        or src.username
        or src.password
    ):
        parser.error("bind and credential-free stream must use the same explicit IP")
    if not os.environ.get("EA_ONVIF_TEST_USER") or not os.environ.get(
        "EA_ONVIF_TEST_PASSWORD"
    ):
        parser.error(
            "set EA_ONVIF_TEST_USER and EA_ONVIF_TEST_PASSWORD for this test fixture"
        )
    httpd = ThreadingHTTPServer((args.bind, args.port), Handler)
    httpd.origin = f"http://{args.bind}:{args.port}"
    httpd.media_ns = MEDIA if args.media == "1" else MEDIA2
    httpd.stream = args.stream
    httpd.width = args.width
    httpd.height = args.height
    httpd.username = os.environ["EA_ONVIF_TEST_USER"]
    httpd.password = os.environ["EA_ONVIF_TEST_PASSWORD"]
    if args.discovery:
        threading.Thread(target=serve_discovery, args=(httpd,), daemon=True).start()
    httpd.serve_forever()
