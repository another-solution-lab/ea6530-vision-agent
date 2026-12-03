"""Bounded, read-only ONVIF onboarding for directly connected IPv4 cameras."""

import base64
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import http.client
import ipaddress
import os
import re
import select
import socket
import ssl
import struct
import subprocess
import sys
import time
import uuid
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from urllib.request import parse_http_list, parse_keqv_list
import xml.etree.ElementTree as ET

SOAP = "http://www.w3.org/2003/05/soap-envelope"
DEVICE = "http://www.onvif.org/ver10/device/wsdl"
MEDIA = "http://www.onvif.org/ver10/media/wsdl"
MEDIA2 = "http://www.onvif.org/ver20/media/wsdl"
SCHEMA = "http://www.onvif.org/ver10/schema"
WSSE = (
    "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd"
)
WSU = (
    "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd"
)
TOKEN = (
    "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0"
)
BINARY = (
    "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0"
)
DISCOVERY = "http://schemas.xmlsoap.org/ws/2005/04/discovery"
ADDRESS = "http://schemas.xmlsoap.org/ws/2004/08/addressing"
LAN_RANGES = tuple(
    ipaddress.ip_network(n)
    for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16")
)
MAX_XML = 262144


class OnvifError(ValueError):
    """Only sanitized, UI-safe diagnostic text may escape this module."""


def _interfaces():
    rows = []
    if sys.platform.startswith("linux"):
        import fcntl

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for _, name in socket.if_nameindex():
                req = struct.pack("256s", name.encode()[:15])
                try:
                    ip, mask = (
                        socket.inet_ntoa(fcntl.ioctl(s, code, req)[20:24])
                        for code in (0x8915, 0x891B)
                    )
                    rows.append((name, ipaddress.IPv4Interface(ip + "/" + mask)))
                except (OSError, ValueError):
                    continue
    elif sys.platform == "darwin":
        output = subprocess.run(
            ["/sbin/ifconfig", "-a"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        ).stdout
        for section in re.split(r"(?m)^(?=\S)", output):
            for ip, mask in re.findall(
                r"\binet (\d+\.\d+\.\d+\.\d+) netmask (0x[\da-fA-F]+)", section
            ):
                rows.append(
                    (
                        section.partition(":")[0],
                        ipaddress.IPv4Interface(
                            ip + "/" + str(ipaddress.IPv4Address(int(mask, 16)))
                        ),
                    )
                )
    return [
        (n, i)
        for n, i in rows
        if any(i.ip in r for r in LAN_RANGES) and i.network.prefixlen >= 8
    ]


def _endpoint(value, networks, peer=None, stream=False):
    value = str(value or "").strip()
    if (
        not value
        or len(value) > 2048
        or any(ord(c) < 33 for c in value)
        or "\\" in value
    ):
        raise OnvifError("设备地址格式无效")
    if "://" not in value:
        if stream:
            raise OnvifError("设备返回的媒体地址无效")
        value = "http://" + value
    try:
        p = urlsplit(value)
        host = ipaddress.IPv4Address(p.hostname or "")
        port = p.port
    except (TypeError, ValueError):
        raise OnvifError("请输入直连局域网设备的 IPv4 地址") from None
    schemes = ("rtsp", "rtsps") if stream else ("http", "https")
    if (
        p.scheme not in schemes
        or p.fragment
        or p.username is not None
        or p.password is not None
        or port == 0
    ):
        raise OnvifError("设备端点协议或认证信息无效")
    if not stream and p.query:
        raise OnvifError("设备服务地址不接受查询参数")
    if peer is not None and str(host) != peer:
        raise OnvifError("设备返回了其他主机的端点")
    if (
        not any(host in r for r in LAN_RANGES)
        or any(host == i.ip for _, i in networks)
        or not any(
            host in i.network
            and host not in (i.network.network_address, i.network.broadcast_address)
            for _, i in networks
        )
    ):
        raise OnvifError("设备地址必须位于本机直连的局域网网段")
    path = (
        p.path
        if p.path and p.path != "/"
        else ("/" if stream else "/onvif/device_service")
    )
    # Bind every subsequent connection to the numeric IP validated above.
    authority = str(host) + (":" + str(port) if port is not None else "")
    return urlunsplit((p.scheme, authority, path, p.query, ""))


def _tag(ns, name):
    return "{%s}%s" % (ns, name)


def _sub(parent, ns, name, value=None):
    node = ET.SubElement(parent, _tag(ns, name))
    if value is not None:
        node.text = str(value)
    return node


def _xml(body):
    if len(body) > MAX_XML:
        raise OnvifError("设备返回的 XML 过大")
    try:
        encoding = "utf-16" if body[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
        text = body.decode(encoding)
    except UnicodeError:
        raise OnvifError("设备返回了不支持的 XML 编码") from None
    if "\x00" in text or re.search(r"<!\s*(DOCTYPE|ENTITY)", text, re.I):
        raise OnvifError("设备返回了不支持的 XML")
    try:
        return ET.fromstring(text)
    except ET.ParseError:
        raise OnvifError("设备未返回有效 ONVIF XML") from None


def _text(node, path):
    return (node.findtext(path, "") or "").strip() if node is not None else ""


def _label(value, secrets=()):
    value = re.sub(r"[\x00-\x1f\x7f]", "", str(value or ""))[:160]
    for secret in secrets:
        if secret:
            value = value.replace(secret, "•••")
    return "" if "://" in value else value


def _probe(mid):
    return (
        f'<s:Envelope xmlns:s="{SOAP}" xmlns:a="{ADDRESS}" xmlns:d="{DISCOVERY}" '
        'xmlns:dn="http://www.onvif.org/ver10/network/wsdl"><s:Header>'
        f"<a:Action>{DISCOVERY}/Probe</a:Action><a:MessageID>{mid}</a:MessageID>"
        "<a:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</a:To></s:Header>"
        "<s:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></s:Body></s:Envelope>"
    ).encode()


class DiscoveryMatch(dict):
    """Public JSON fields plus the server-side identity received in a solicited reply."""

    def __init__(self, *, address, ip, name, hardware):
        super().__init__(address=address, ip=ip, name=name, hardware=hardware)
        self._observed = (address, ip, name, hardware)

    @property
    def observed(self):
        return self._observed


def _matches(data, peer, mid, nets):
    doc = _xml(data)
    if _text(doc, ".//{*}RelatesTo") != mid:
        return []
    rows = []
    for match in doc.findall(".//" + _tag(DISCOVERY, "ProbeMatch")):
        for xaddr in _text(match, "{*}XAddrs").split():
            try:
                address = _endpoint(xaddr, nets, peer)
            except OnvifError:
                continue
            scopes = _text(match, "{*}Scopes").split()

            def scope(name):
                prefix = "onvif://www.onvif.org/" + name + "/"
                return next(
                    (
                        _label(unquote(v[len(prefix) :]))
                        for v in scopes
                        if v.startswith(prefix)
                    ),
                    "",
                )

            rows.append(
                DiscoveryMatch(
                    address=address,
                    ip=peer,
                    name=scope("name"),
                    hardware=scope("hardware"),
                )
            )
    return rows


def discover(timeout=2.0, interface=None):
    """Return public WS-Discovery candidates; never send credentials or probe whole subnets."""
    nets = _interfaces()
    rows = [(n, i) for n, i in nets if interface is None or interface in (n, str(i.ip))]
    if not rows:
        raise OnvifError("没有可用于发现的直连 IPv4 网卡")
    mid = "urn:uuid:" + str(uuid.uuid4())
    found = {}
    with ExitStack() as stack:
        sockets = []
        for _, i in rows:
            sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            try:
                sock.bind((str(i.ip), 0))
                sock.setsockopt(
                    socket.IPPROTO_IP,
                    socket.IP_MULTICAST_IF,
                    socket.inet_aton(str(i.ip)),
                )
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
                sock.sendto(_probe(mid), ("239.255.255.250", 3702))
                sockets.append(sock)
            except OSError:
                continue
        if not sockets:
            raise OnvifError("局域网发现报文未能发送")
        deadline = time.monotonic() + max(0.2, min(float(timeout), 4.0))
        while time.monotonic() < deadline and len(found) < 64:
            ready, _, _ = select.select(
                sockets, [], [], max(0, deadline - time.monotonic())
            )
            for sock in ready:
                data, (peer, _) = sock.recvfrom(65535)
                try:
                    for row in _matches(data, peer, mid, nets):
                        found[row["address"]] = row
                except OnvifError:
                    continue
    return sorted(
        found.values(),
        key=lambda row: (int(ipaddress.IPv4Address(row["ip"])), row["address"]),
    )


class _Denied(OnvifError):
    pass


def _digest_header(challenge, path, user, password, nc):
    try:
        values = parse_keqv_list(parse_http_list(challenge.strip()[7:]))
        realm, nonce = values["realm"], values["nonce"]
        alg = values.get("algorithm", "MD5").upper()
        kind = alg.removesuffix("-SESS")
        hashing = {"MD5": hashlib.md5, "SHA-256": hashlib.sha256}[kind]
        qops = values.get("qop", "").lower().split(",")
        if qops != [""] and "auth" not in [v.strip() for v in qops]:
            raise ValueError

        def enc(value):
            return hashing(value.encode()).hexdigest()

        cnonce, number = os.urandom(12).hex(), "%08x" % nc
        a1 = enc(f"{user}:{realm}:{password}")
        if alg.endswith("-SESS"):
            a1 = enc(f"{a1}:{nonce}:{cnonce}")
        a2 = enc("POST:" + path)
        digest = (
            enc(f"{a1}:{nonce}:{number}:{cnonce}:auth:{a2}")
            if values.get("qop")
            else enc(f"{a1}:{nonce}:{a2}")
        )
        fields = dict(
            username=user, realm=realm, nonce=nonce, uri=path, response=digest
        )
        if "opaque" in values:
            fields["opaque"] = values["opaque"]
        if values.get("qop") or alg.endswith("-SESS"):
            fields["cnonce"] = cnonce
        if any(re.search(r"[\x00-\x1f\x7f]", v) for v in fields.values()):
            raise ValueError
        quoted = [
            k + '="' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
            for k, v in fields.items()
        ]
        quoted.append("algorithm=" + alg)
        if values.get("qop"):
            quoted.extend(("qop=auth", "nc=" + number))
        return "Digest " + ", ".join(quoted)
    except (ValueError, KeyError, UnicodeError):
        raise OnvifError("设备要求的 HTTP Digest 认证参数不受支持") from None


class _Client:
    def __init__(self, username, password, timeout):
        self.user, self.password = username, password
        self.offset = timedelta()
        self.challenges = {}
        self.nc = 0
        self.timeout = max(0.5, min(5, float(timeout)))
        self.deadline = time.monotonic() + self.timeout * 5

    def _security(self, header):
        security = _sub(header, WSSE, "Security")
        security.set(_tag(SOAP, "mustUnderstand"), "true")
        token = _sub(security, WSSE, "UsernameToken")
        nonce = os.urandom(20)
        created = (datetime.now(timezone.utc) + self.offset).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        digest = hashlib.sha1(
            nonce + created.encode() + self.password.encode()
        ).digest()
        _sub(token, WSSE, "Username", self.user)
        _sub(token, WSSE, "Password", base64.b64encode(digest).decode()).set(
            "Type", TOKEN + "#PasswordDigest"
        )
        _sub(token, WSSE, "Nonce", base64.b64encode(nonce).decode()).set(
            "EncodingType", BINARY + "#Base64Binary"
        )
        _sub(token, WSU, "Created", created)

    def _http(self, url, action, data, auth):
        p = urlsplit(url)
        t = min(self.timeout, max(0, self.deadline - time.monotonic()))
        if t <= 0:
            raise OnvifError("读取设备信息超时")
        headers = {
            "Content-Type": f'application/soap+xml; charset=utf-8; action="{action}"',
            "Connection": "close",
        }
        challenge = self.challenges.get((p.scheme, p.netloc))
        if auth and self.user and challenge:
            self.nc += 1
            headers["Authorization"] = _digest_header(
                challenge, p.path, self.user, self.password, self.nc
            )
        conn = (
            http.client.HTTPSConnection
            if p.scheme == "https"
            else http.client.HTTPConnection
        )(p.hostname, p.port, timeout=t)
        try:
            conn.request("POST", p.path, data, headers)
            response = conn.getresponse()
            auth_header = next(
                (
                    v
                    for k, v in response.getheaders()
                    if k.lower() == "www-authenticate"
                    and v.lower().startswith("digest ")
                ),
                None,
            )
            if response.status == 401 and auth_header:
                self.challenges[(p.scheme, p.netloc)] = auth_header
            if response.status in (401, 403):
                raise _Denied(
                    "摄像头拒绝 ONVIF 认证（HTTP %d），请核对 ONVIF 专用账号和权限"
                    % response.status
                )
            if 300 <= response.status < 400:
                raise OnvifError("设备返回重定向，已停止读取")
            if response.status not in (200, 400, 500):
                raise OnvifError("设备服务不可用（HTTP %d）" % response.status)
            parts = bytearray()
            while len(parts) <= MAX_XML:
                if time.monotonic() >= self.deadline:
                    raise OnvifError("读取设备信息超时")
                chunk = response.read1(min(16384, MAX_XML + 1 - len(parts)))
                if not chunk:
                    break
                parts.extend(chunk)
            return _xml(bytes(parts))
        except (OSError, UnicodeError, http.client.HTTPException, ssl.SSLError):
            raise OnvifError("未能连接指定设备的 ONVIF 服务") from None
        finally:
            conn.close()

    def call(self, url, ns, method, params=None, auth=True):
        env = ET.Element(_tag(SOAP, "Envelope"))
        header = _sub(env, SOAP, "Header")
        if self.user and auth:
            self._security(header)
        op = _sub(_sub(env, SOAP, "Body"), ns, method)
        if params:
            params(op)
        body = ET.tostring(env, encoding="utf-8", xml_declaration=True)
        p = urlsplit(url)
        key = (p.scheme, p.netloc)
        known = key in self.challenges
        try:
            doc = self._http(url, ns + "/" + method, body, auth)
        except _Denied:
            # A 401 Digest challenge precedes the one authenticated HTTP request.
            if not (auth and self.user and not known and key in self.challenges):
                raise
            doc = self._http(url, ns + "/" + method, body, auth)
        fault = doc.find(".//" + _tag(SOAP, "Fault"))
        if fault is not None:
            code = " ".join(
                (n.text or "") for n in fault.iter() if n.tag.endswith("}Value")
            )
            if "NotAuthorized" in code or "FailedAuthentication" in code:
                raise _Denied(
                    "摄像头拒绝 ONVIF 认证（SOAP Fault），请核对 ONVIF 专用账号和权限"
                )
            raise OnvifError("设备拒绝 ONVIF " + method + " 操作")
        node = doc.find("./" + _tag(SOAP, "Body") + "/" + _tag(ns, method + "Response"))
        if node is None:
            raise OnvifError("设备返回了无法识别的 ONVIF 操作响应")
        return node


class CameraInspection:
    def __init__(self, public, streams, username, password):
        self._public = public
        self._streams = streams
        self._username = username
        self._password = password

    def public(self):
        """Browser-facing fields only: never include credentials, stream URI, or vendor tokens."""
        return deepcopy(self._public)

    def stream_url(self, profile_id):
        """Private registration input only. Never serialize or log this URL."""
        if not isinstance(profile_id, str) or profile_id not in self._streams:
            raise OnvifError("请选择已核验的媒体配置")
        p = urlsplit(self._streams[profile_id])
        userinfo = (
            (
                quote(self._username, safe="")
                + ":"
                + quote(self._password, safe="")
                + "@"
            )
            if self._username
            else ""
        )
        return urlunsplit((p.scheme, userinfo + p.netloc, p.path, p.query, ""))


def _clock(client, address):
    try:
        clock = client.call(address, DEVICE, "GetSystemDateAndTime", auth=False)
        utc = clock.find(".//{*}UTCDateTime")
        if utc is not None:
            values = [
                int(_text(utc, ".//{*}" + item))
                for item in ("Year", "Month", "Day", "Hour", "Minute", "Second")
            ]
            client.offset = datetime(*values, tzinfo=timezone.utc) - datetime.now(
                timezone.utc
            )
    except (OnvifError, ValueError, OverflowError):
        pass


def _service_urls(client, address, nets, ip):
    candidates = []

    def add(ns, url):
        if ns in (MEDIA, MEDIA2) and url:
            try:
                candidates.append((ns, _endpoint(url, nets, ip)))
            except OnvifError:
                pass

    try:
        services = client.call(
            address,
            DEVICE,
            "GetServices",
            lambda node: _sub(node, DEVICE, "IncludeCapability", "false"),
        )
        for service in services.findall("{*}Service"):
            add(_text(service, "{*}Namespace"), _text(service, "{*}XAddr"))
    except _Denied:
        raise
    except OnvifError:
        pass
    if not candidates:
        caps = client.call(
            address,
            DEVICE,
            "GetCapabilities",
            lambda n: _sub(n, DEVICE, "Category", "Media"),
        )
        add(MEDIA, _text(caps, ".//{*}Media/{*}XAddr"))
    return sorted(set(candidates), key=lambda v: v[0] != MEDIA)


def _profiles(client, ns, url, nets, ip, secrets):
    profiles = client.call(
        url,
        ns,
        "GetProfiles",
        (lambda n: _sub(n, ns, "Type", "VideoEncoder")) if ns == MEDIA2 else None,
    )
    rows, streams = [], {}
    for profile in profiles.findall("{*}Profiles")[:8]:
        token = profile.get("token", "")
        if not token or len(token) > 256:
            continue

        def stream_request(op):
            if ns == MEDIA:
                setup = _sub(op, ns, "StreamSetup")
                _sub(setup, SCHEMA, "Stream", "RTP-Unicast")
                _sub(_sub(setup, SCHEMA, "Transport"), SCHEMA, "Protocol", "RTSP")
            else:
                _sub(op, ns, "Protocol", "RTSP")
            _sub(op, ns, "ProfileToken", token)

        try:
            response = client.call(url, ns, "GetStreamUri", stream_request)
            stream = _endpoint(_text(response, ".//{*}Uri"), nets, ip, True)
        except _Denied:
            raise
        except OnvifError:
            continue
        enc = profile.find(".//{*}VideoEncoderConfiguration")
        if enc is None:
            enc = profile.find(".//{*}Configurations/{*}VideoEncoder")
        ident = "p" + str(len(rows) + 1)
        dims = [_text(enc, ".//{*}Resolution/{*}" + k) for k in ("Width", "Height")]
        rows.append(
            dict(
                id=ident,
                name=_label(_text(profile, "{*}Name"), secrets) or ident,
                codec=_label(_text(enc, "{*}Encoding"), secrets),
                width=int(dims[0])
                if dims[0].isdecimal() and len(dims[0]) <= 5
                else None,
                height=int(dims[1])
                if dims[1].isdecimal() and len(dims[1]) <= 5
                else None,
            )
        )
        streams[ident] = stream
    return rows, streams


def inspect_camera(address, username="", password="", timeout=3.0):
    """Read identity and advertised same-device RTSP profiles. No settings are changed."""
    if not all(
        isinstance(v, str) and len(v) <= 256 and not re.search(r"[\x00-\x1f\x7f]", v)
        for v in (username, password)
    ):
        raise OnvifError("ONVIF 凭据格式无效")
    nets = _interfaces()
    address = _endpoint(address, nets)
    if password and password in unquote(urlsplit(address).path):
        raise OnvifError("请在凭据字段填写密码")
    ip = urlsplit(address).hostname
    client = _Client(username, password, timeout)
    _clock(client, address)
    info = client.call(address, DEVICE, "GetDeviceInformation")
    secrets = (password, username)
    public = dict(
        address=address,
        ip=ip,
        manufacturer=_label(_text(info, "{*}Manufacturer"), secrets),
        model=_label(_text(info, "{*}Model"), secrets),
        firmware=_label(_text(info, "{*}FirmwareVersion"), secrets),
    )
    for ns, url in _service_urls(client, address, nets, ip):
        try:
            rows, streams = _profiles(client, ns, url, nets, ip, secrets)
            if rows:
                public.update(profiles=rows)
                return CameraInspection(public, streams, username, password)
        except _Denied:
            raise
        except OnvifError:
            continue
    raise OnvifError("设备未提供可用的同主机 ONVIF/RTSP 媒体配置")
