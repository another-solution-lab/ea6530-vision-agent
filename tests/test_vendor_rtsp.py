"""Check brand/model binding against solicited WS-Discovery fixture packets."""

import ipaddress
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from urllib.parse import quote, unquote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import onvif_camera as wsd  # noqa: E402
import vendor_rtsp as vendor  # noqa: E402

NETS = [("fixture", ipaddress.IPv4Interface("192.168.50.10/24"))]
IP = "192.168.50.101"
MID = "urn:uuid:fixture"


def reply(name, hardware, relates=MID):
    doc = wsd.ET.Element(wsd._tag(wsd.SOAP, "Envelope"))
    h = wsd._sub(doc, wsd.SOAP, "Header")
    wsd._sub(h, wsd.ADDRESS, "RelatesTo", relates)
    matches = wsd._sub(wsd._sub(doc, wsd.SOAP, "Body"), wsd.DISCOVERY, "ProbeMatches")
    item = wsd._sub(matches, wsd.DISCOVERY, "ProbeMatch")
    wsd._sub(item, wsd.DISCOVERY, "XAddrs", "http://" + IP + "/onvif/device_service")
    wsd._sub(
        item,
        wsd.DISCOVERY,
        "Scopes",
        "onvif://www.onvif.org/name/"
        + quote(name)
        + " onvif://www.onvif.org/hardware/"
        + quote(hardware),
    )
    return wsd._matches(wsd.ET.tostring(doc), IP, MID, NETS)


class VendorStreams(unittest.TestCase):
    def setUp(self):
        network = patch.object(vendor, "_interfaces", return_value=NETS)
        network.start()
        self.addCleanup(network.stop)

    def test_six_single_channel_formats(self):
        table = [
            ("HIKVISION", "DS-IPC-B12HV3-IA", "/Streaming/Channels/101"),
            ("Hikvision", "DS-2CD2143G2-IU", "/Streaming/Channels/101"),
            ("Dahua", "DH-IPC-HFW2441S-S", "/cam/realmonitor?channel=1&subtype=0"),
            (
                "AXIS",
                "AXIS M2035-LE",
                "/axis-media/media.amp?camera=1&videocodec=h264&resolution=1920x1080",
            ),
            (
                "AXIS",
                "P3265-LVE",
                "/axis-media/media.amp?camera=1&videocodec=h264&resolution=1920x1080",
            ),
            ("TP-Link VIGI", "C340", "/stream1"),
        ]
        for name, hardware, path in table:
            with self.subTest(hardware=hardware):
                row = reply(name, hardware)[0]
                url, info = vendor.match_vendor_stream(row, "test@name", "fixture:/#")
                p = urlsplit(url)
                self.assertEqual((p.hostname, p.port), (IP, 554))
                self.assertEqual(unquote(p.password), "fixture:/#")
                self.assertEqual(p.path + ("?" + p.query if p.query else ""), path)
                self.assertEqual(info["source"], "ws_discovery")
                self.assertEqual(info["profile"], "main")
                self.assertEqual(
                    set(info), {"ip", "manufacturer", "model", "source", "profile"}
                )
                self.assertNotIn("fixture", json.dumps(info))

    def test_ignore_ambiguous_and_user_fields(self):
        complete = reply("HIKVISION DS-IPC-B12HV3-IA", "DS-IPC-B12HV3-IA")[0]
        copied = json.loads(json.dumps(complete))
        self.assertIsNone(vendor.match_vendor_stream(copied, "x", "y"))
        complete["ip"] = "203.0.113.8"
        complete["hardware"] = "C340"
        self.assertEqual(
            urlsplit(vendor.match_vendor_stream(complete, "x", "y")[0]).hostname, IP
        )
        self.assertEqual(reply("HIKVISION", "DS-IPC-B12HV3-IA", "wrong"), [])
        for name, hardware in [
            ("Generic", "00:11:22:33:44:55"),
            ("Camera", "C340"),
            ("VIGI", "C340I"),
            ("Dahua", "IPC-HFW2441S-S2"),
            ("HIKVISION", "DS-IPC-B12HV3-IA(T)"),
            ("Dahua IPC-HFW2441S-S", "IPC-HFW2441S-S2"),
            ("AXIS P3265-LVE", "Hikvision DS-2CD2143G2-IU"),
            ("HIKVISION NVR", "DS-IPC-B12HV3-IA"),
            ("Hanwha", "QNO-7082R"),
            ("VIVOTEK", "FD9369"),
        ]:
            with self.subTest(name=name, hardware=hardware):
                self.assertIsNone(
                    vendor.match_vendor_stream(reply(name, hardware)[0], "x", "y")
                )

    def test_exact_model_in_name_with_mac_hardware(self):
        row = reply("HIKVISION DS-IPC-B12HV3-IA", "00:11:22:33:44:55")[0]
        self.assertEqual(
            vendor.match_vendor_stream(row, "x", "y")[1]["model"], "DS-IPC-B12HV3-IA"
        )


if __name__ == "__main__":
    unittest.main()
