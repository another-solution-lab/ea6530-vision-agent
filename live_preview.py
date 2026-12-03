"""Fan out the camera capture's fragmented MP4 stream to MSE consumers."""
from collections import deque
import struct
import threading
import time
import uuid


def _payload(box, name):
    # FFmpeg emits these header boxes in a single-video, non-encrypted track.
    start = box.find(name)
    if start < 4:
        raise ValueError("MP4 header missing " + name.decode("ascii"))
    n = int.from_bytes(box[start - 4:start], "big")
    if n < 8 or start - 4 + n > len(box):
        raise ValueError("invalid MP4 header box")
    return box[start + 4:start - 4 + n]


class _MP4Writer:
    def __init__(self, parent, epoch, codec):
        self.parent, self.epoch, self.codec = parent, epoch, codec
        self.pending = bytearray()
        self.header = b""
        self.moof = None
        self.nal_len = 4
        self.timescale = 0
        self.pts = 0.0

    def feed(self, chunk):
        self.pending.extend(chunk)
        while len(self.pending) >= 8:
            size, kind = struct.unpack_from(">I4s", self.pending)
            if size < 8 or size > self.parent.max_bytes:
                raise ValueError("live MP4 box outside memory budget")
            if len(self.pending) < size:
                return
            box = bytes(self.pending[:size])
            del self.pending[:size]
            if kind == b"ftyp":
                self.header = box
            elif kind == b"moov":
                mdhd = _payload(box, b"mdhd")
                at = 20 if mdhd[0] == 1 else 12
                self.timescale = int.from_bytes(mdhd[at:at + 4], "big")
                if not self.timescale:
                    raise ValueError("invalid MP4 media timescale")
                if self.codec == "h264":
                    config = _payload(box, b"avcC")
                    codec_id = "avc1." + config[1:4].hex().upper()
                    self.nal_len = (config[4] & 3) + 1
                else:
                    config = _payload(box, b"hvcC")
                    profile = ("", "A", "B", "C")[config[1] >> 6] + str(config[1] & 31)
                    compat = int(f"{int.from_bytes(config[2:6], 'big'):032b}"[::-1], 2)
                    level = ("H" if config[1] & 32 else "L") + str(config[12])
                    constraints = "".join(f".{n:02X}" for n in config[6:12].rstrip(b"\0"))
                    codec_id = f"hvc1.{profile}.{compat:X}.{level}{constraints}"
                    self.nal_len = (config[21] & 3) + 1
                if not self.header:
                    raise ValueError("missing ftyp")
                self.parent._init(self.epoch, self.header + box, f'video/mp4; codecs="{codec_id}"')
            elif kind == b"moof":
                stamp = _payload(box, b"tfdt")
                self.pts = int.from_bytes(stamp[4:12 if stamp[0] else 8], "big") / self.timescale
                self.moof = box
            elif kind == b"mdat" and self.moof is not None:
                self.parent._publish(self.epoch, self.pts, self._key(box), self.moof + box)
                self.moof = None

    def _key(self, mdat):
        i = 8
        while i + self.nal_len < len(mdat):
            size = int.from_bytes(mdat[i:i + self.nal_len], "big")
            i += self.nal_len
            if not size or i + size > len(mdat):
                return False
            header = mdat[i]
            if self.codec == "h264":
                kind = header & 31
                if 1 <= kind <= 5:
                    return kind == 5
            else:
                kind = (header >> 1) & 63
                if kind <= 31:
                    return 16 <= kind <= 21
            i += size
        return False

    def finish(self):
        self.parent._finish(self.epoch)


class LivePreview:
    """One instance per camera, shared by every viewer. All bytes stay in RAM."""
    def __init__(self, max_bytes=8*1024**2, max_fragments=48):
        self.max_bytes = max_bytes
        self.max_fragments = max_fragments
        self._lock = threading.RLock()
        self._epoch = ""
        self._frags = deque()
        self._initial = b""
        self._mime = ""
        self._size = 0
        self._seq = 0
        self._closed = True
        self._updated = 0.0

    def writer(self, codec):
        with self._lock:
            self._epoch = uuid.uuid4().hex[:16]
            self._frags.clear()
            self._initial = b""
            self._mime = ""
            self._size = self._seq = 0
            self._closed = False
            self._updated = 0.0
            return _MP4Writer(self, self._epoch, codec)

    def _init(self, epoch, data, mime):
        with self._lock:
            if epoch == self._epoch:
                self._initial, self._mime = data, mime

    def _publish(self, epoch, pts, key, data):
        with self._lock:
            if epoch != self._epoch or self._closed:
                return
            self._seq += 1
            self._frags.append((self._seq, pts, key, data))
            self._size += len(data)
            self._updated = time.monotonic()
            while self._size > self.max_bytes or len(self._frags) > self.max_fragments:
                self._size -= len(self._frags.popleft()[3])

    def _finish(self, epoch):
        with self._lock:
            if epoch == self._epoch:
                self._closed = True

    def manifest(self):
        with self._lock:
            key = next((f[0] for f in reversed(self._frags) if f[2]), None)
            ready = bool(self._initial and key is not None)
            return {"epoch": self._epoch, "mime": self._mime, "first": self._frags[0][0] if ready else None,
                    "key": key if ready else None, "latest": self._seq if ready else None,
                    "latest_pts": self._frags[-1][1] if ready else None, "ready": ready, "closed":self._closed,
                    "buffer_bytes":self._size, "age_s": round(time.monotonic()-self._updated, 2) if self._updated else None}

    def init(self, epoch):
        with self._lock:
            if epoch != self._epoch or not self._initial:
                raise KeyError("live init unavailable")
            return self._initial

    def fragment(self, epoch, seq):
        with self._lock:
            if epoch != self._epoch or not self._frags:
                raise KeyError("live fragment unavailable")
            idx = int(seq) - self._frags[0][0]
            if not 0 <= idx < len(self._frags):
                raise KeyError("live fragment expired")
            return self._frags[idx][3]

    def snapshot(self, after_epoch=None, after_seq=None, limit=12):
        with self._lock:
            meta = self.manifest()
            reset = meta["ready"] and (after_epoch != self._epoch or after_seq is None
                    or not meta["first"] - 1 <= after_seq <= meta["latest"])
            start = meta["key"] if reset else (after_seq or 0) + 1
            chunks = [v for v in self._frags if meta["ready"] and v[0] >= start][:max(1,min(limit,48))]
            return dict(meta, reset=reset, init=self._initial if reset else None, chunks=chunks)
