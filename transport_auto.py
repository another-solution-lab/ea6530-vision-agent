"""Bounded RTSP transport selection, with an in-process preference after reconnects."""
from collections import OrderedDict
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess
from threading import Lock

_choices = OrderedDict()
_lock = Lock()


def _key(url):
    return hashlib.sha256(str(url).encode()).digest()


def _remember(url, protocol):
    with _lock:
        key = _key(url)
        _choices[key] = protocol
        _choices.move_to_end(key)
        while len(_choices) > 128:
            _choices.popitem(last=False)


def choose_transport(url, preference="auto"):
    if preference not in (None,"auto","tcp","udp"):
        raise ValueError("传输方式无效")
    with _lock:
        return _choices.get(_key(url), preference if preference in ("tcp","udp") else "tcp")


def report_failure(url, actual):
    if actual in ("tcp","udp"):
        _remember(url, "udp" if actual == "tcp" else "tcp")


class StreamAuthenticationError(ValueError):
    pass


def probe_transport(url, preference="auto", timeout=5):
    exe = "/usr/local/bin/ffprobe" if Path("/usr/local/bin/ffprobe").is_file() else shutil.which("ffprobe")
    if not exe:
        raise ValueError("设备缺少视频流探测工具")
    first = choose_transport(url, preference)
    for protocol in (first, "udp" if first == "tcp" else "tcp"):
        args = [exe,"-v","error","-rtsp_transport",protocol,"-analyzeduration","1200000","-probesize","1000000",
                "-read_intervals","%+#1","-select_streams","v:0","-show_packets","-show_streams",
                "-show_entries","packet=size:stream=codec_name,width,height,avg_frame_rate","-of","json",url]
        try:
            proc = subprocess.run(args,capture_output=True,timeout=timeout,check=True)
            out = json.loads(proc.stdout)
            s = out["streams"][0]
            if not any(int(p.get("size",0)) > 0 for p in out.get("packets",[])):
                continue
            if s.get("codec_name") not in {"h264","hevc"} or min(int(s.get("width",0)),int(s.get("height",0))) <= 0:
                continue
            _remember(url,protocol)
            return {"codec":s["codec_name"],"width":s["width"],"height":s["height"],
                    "frame_rate":s.get("avg_frame_rate",""),"transport":protocol}
        except subprocess.CalledProcessError as exc:
            if re.search(rb"\b(?:401 Unauthorized|403 Forbidden)\b", exc.stderr or b"", re.I):
                raise StreamAuthenticationError("摄像头拒绝实时预览，请核对 RTSP 账号和权限") from None
            continue
        except (subprocess.TimeoutExpired,OSError,KeyError,IndexError,ValueError,TypeError):
            continue
    raise ValueError("TCP 和 UDP 均未收到支持的视频帧，请检查地址和凭据")
