"""Generate one documented primary RTSP candidate from a board-observed camera identity."""

from dataclasses import dataclass
import re
import unicodedata
from urllib.parse import quote, urlsplit

from onvif_camera import DiscoveryMatch, OnvifError, _endpoint, _interfaces


@dataclass(frozen=True)
class CameraModel:
    manufacturer: str
    model: str
    advertised: tuple
    path: str


_HIK = "/Streaming/Channels/101"
_AXIS = "/axis-media/media.amp?camera=1&videocodec=h264&resolution=1920x1080"
MODELS = (
    CameraModel("Hikvision", "DS-IPC-B12HV3-IA", ("DS-IPC-B12HV3-IA",), _HIK),
    CameraModel("Hikvision", "DS-2CD2143G2-IU", ("DS-2CD2143G2-IU",), _HIK),
    CameraModel(
        "Dahua",
        "IPC-HFW2441S-S",
        ("IPC-HFW2441S-S", "DH-IPC-HFW2441S-S"),
        "/cam/realmonitor?channel=1&subtype=0",
    ),
    CameraModel("Axis", "M2035-LE", ("M2035-LE",), _AXIS),
    CameraModel("Axis", "P3265-LVE", ("P3265-LVE",), _AXIS),
    CameraModel("TP-Link", "VIGI C340", ("VIGI C340", "C340"), "/stream1"),
)
BRANDS = {
    "Hikvision": r"\bHIKVISION\b|海康威视",
    "Dahua": r"\bDAHUA\b|大华",
    "Axis": r"\bAXIS\b|安讯士",
    "TP-Link": r"\bTP[- ]?LINK\b|\bVIGI\b|普联",
    "Hanwha": r"\bHANWHA\b|\bWISENET\b|韩华",
    "VIVOTEK": r"\bVIVOTEK\b|晶睿",
}


def match_vendor_stream(device, username, password):
    """Return a private URL and public source metadata, or None for standard ONVIF.

    A deserialized map, address-only entry, ambiguous brand, recorder or an
    unlisted variant cannot select a vendor path. Never log the first tuple item.
    """
    if not isinstance(device, DiscoveryMatch):
        return None
    address, ip, name, hardware = device.observed
    text = unicodedata.normalize("NFKC", name + " " + hardware).upper()
    if re.search(
        r"\b(?:NVR|DVR|XVR|ENCODER|MULTISENSOR|MULTI-SENSOR)\b|录像机|多目", text
    ):
        return None
    brands = {vendor for vendor, pattern in BRANDS.items() if re.search(pattern, text)}
    found = []
    hardware = unicodedata.normalize("NFKC", hardware).upper().strip()
    generic_hw = hardware in {
        "",
        "GENERIC",
        "IPC",
        "IPCAM",
        "IP CAMERA",
        "NETWORK CAMERA",
    } or re.fullmatch(r"(?:[\dA-F]{2}[:-]){5}[\dA-F]{2}|[\dA-F]{12}", hardware)
    for model in MODELS:
        if brands and brands != {model.manufacturer}:
            continue
        for alias in model.advertised:
            pattern = r"(?<![A-Z0-9_-])" + re.escape(alias) + r"(?![A-Z0-9_+/(.-])"
            if not re.search(pattern, text) or (
                not generic_hw and not re.search(pattern, hardware)
            ):
                continue
            # A bare 'C340' is ambiguous without the VIGI/TP-Link family name.
            if not brands and (hardware != alias or alias == "C340"):
                continue
            found.append(model)
            break
    if len(found) != 1:
        return None
    if not all(
        isinstance(v, str) and len(v) <= 256 and not re.search(r"[\x00-\x1f\x7f]", v)
        for v in (username, password)
    ) or (password and not username):
        raise OnvifError("RTSP 凭据格式无效")
    nets = _interfaces()
    checked = _endpoint(address, nets, peer=ip)
    if urlsplit(checked).hostname != ip:
        return None
    model = found[0]
    credentials = (
        quote(username, safe="") + ":" + quote(password, safe="") + "@"
        if username
        else ""
    )
    url = "rtsp://" + credentials + ip + ":554" + model.path
    return url, dict(
        ip=ip,
        manufacturer=model.manufacturer,
        model=model.model,
        source="ws_discovery",
        profile="main",
    )
