"""Directory-bound event media. Directory descriptors pin writes to the selected volume."""

from contextlib import contextmanager
import errno
import fcntl
from heapq import nsmallest
import os
from pathlib import Path
import re
import shutil
import stat
import uuid


_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_OFFLINE = "存储目录不可用，请检查挂载、权限和剩余空间"
MIN_FREE_BYTES = 128 * 1024**2
_DIRECTORY_PAGE_SIZE = 100
_SPECIAL_TREES = frozenset(("dev", "proc", "sys"))


class MediaStorageError(OSError):
    """A recording cannot be archived on the selected volume."""


def _absolute_path(value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("请输入板端绝对目录")
    raw = Path(value)
    if not raw.is_absolute() or ".." in raw.parts or any(ord(c) < 32 for c in str(raw)):
        raise ValueError("请输入有效的板端绝对目录")
    return Path("/").joinpath(*raw.parts[1:])


def requested_path(value, *, resolve_links=True):
    raw = _absolute_path(value)
    try:
        path = raw.resolve() if resolve_links else raw
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("无法解析存储目录") from exc
    if path == Path("/"):
        raise ValueError("请选择用于事件素材的目录")
    return path


@contextmanager
def directory(path, *, create=False):
    """Open every canonical path component without following replacement symlinks."""
    path = Path(path)
    anchor = path
    if create:
        # Keep the observed backing directory even for bind mounts and nonstandard
        # mount points. Children must never be created under a replacement parent.
        while True:
            try:
                identity = anchor.stat()
                break
            except FileNotFoundError:
                anchor = anchor.parent
    fd = os.open("/", _DIRECTORY)
    try:
        component = Path("/")
        for part in path.parts[1:]:
            component /= part
            if create and anchor in component.parents:
                try:
                    os.mkdir(part, mode=0o750, dir_fd=fd)
                except FileExistsError:
                    pass
            child = os.open(part, _DIRECTORY, dir_fd=fd)
            if create and component == anchor and not os.path.samestat(identity, os.fstat(child)):
                os.close(child)
                raise OSError(errno.ENODEV, _OFFLINE)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _directory_id(fd):
    observed = os.fstat(fd)
    return f"v1-{observed.st_dev:x}-{observed.st_ino:x}"


def _visible_name(name):
    return (isinstance(name, str) and bool(name) and not name.startswith(".") and "/" not in name
            and all(ord(c) >= 32 and ord(c) != 127 and not 0xD800 <= ord(c) <= 0xDFFF for c in name))


def browse_directories(path, after=None):
    """Return a bounded alphabetical page from an existing directory, without following links."""
    path = _absolute_path(path)
    parts = path.parts[1:]
    if (parts and parts[0] in _SPECIAL_TREES) or not all(_visible_name(name) for name in parts):
        raise ValueError("该目录不能在存储目录选择器中浏览")
    if after is not None and (not _visible_name(after) or len(after) > 255):
        raise ValueError("目录翻页位置无效，请重新打开目录")
    is_root = not parts
    try:
        with directory(path) as fd, os.scandir(fd) as entries:
            names = (entry.name for entry in entries
                     if (after is None or entry.name > after) and _visible_name(entry.name)
                     and not (is_root and entry.name in _SPECIAL_TREES)
                     and entry.is_dir(follow_symlinks=False))
            page = nsmallest(_DIRECTORY_PAGE_SIZE + 1, names)
            selectable = (not is_root and not (os.fstatvfs(fd).f_flag & os.ST_RDONLY)
                          and os.access(".", os.W_OK | os.X_OK, dir_fd=fd))
            identity = _directory_id(fd)
    except PermissionError as exc:
        raise ValueError("没有权限浏览该目录") from exc
    except OSError as exc:
        raise ValueError("目录不存在、是符号链接或已无法访问，请重新选择") from exc
    children = [{"name": name, "path": str(path / name)} for name in page[:_DIRECTORY_PAGE_SIZE]]
    return dict(path=str(path), parent=None if is_root else str(path.parent),
                directories=children, selectable=selectable, selection_id=identity,
                next_after=children[-1]["name"] if len(page) > _DIRECTORY_PAGE_SIZE else None)


def _marker(token):
    return ".ea6530-event-storage-" + token


def _validate_marker(fd, token):
    if token.startswith("inode:"):
        st = os.fstat(fd)
        if token != f"inode:{st.st_dev}:{st.st_ino}":
            raise OSError(errno.ENODEV, _OFFLINE)
        return
    if token == "unbound":
        raise OSError(errno.ENODEV, _OFFLINE)
    st = os.stat(_marker(token), dir_fd=fd, follow_symlinks=False)
    if not stat.S_ISREG(st.st_mode) or st.st_size != 0:
        raise OSError(errno.ENODEV, _OFFLINE)


@contextmanager
def bound_root(root):
    with directory(root["path"]) as fd:
        _validate_marker(fd, root["token"])
        yield fd


def _probe(fd):
    name = ".write-test-" + uuid.uuid4().hex
    probe = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=fd)
    try:
        os.write(probe, b"1")
    finally:
        os.close(probe)
        os.unlink(name, dir_fd=fd)


def _check_selection(fd, selection_id):
    if selection_id is not None and selection_id != _directory_id(fd):
        raise ValueError("所选目录已变化，请重新选择目录")


def register_root(db, path, *, bootstrap=False, selection_id=None):
    row = db.execute("SELECT * FROM event_media_roots WHERE path=?", (str(path),)).fetchone()
    if row and row["token"] != "unbound":
        with bound_root(row) as fd:
            _check_selection(fd, selection_id)
            _probe(fd)
        return row["id"]
    token = uuid.uuid4().hex
    try:
        with directory(path, create=selection_id is None) as fd:
            _check_selection(fd, selection_id)
            if not bootstrap:
                _probe(fd)
            marker = _marker(token)
            try:
                file_fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=fd)
                os.close(file_fd)
                os.fsync(fd)
            except OSError:
                if not bootstrap:
                    raise
                # A completely full or read-only legacy volume can still serve old clips.
                st = os.fstat(fd)
                token = f"inode:{st.st_dev}:{st.st_ino}"
    except OSError:
        if not bootstrap:
            raise
        token = "unbound"  # Allow opening settings even when legacy media is inaccessible.
    if row:
        db.execute("UPDATE event_media_roots SET token=? WHERE id=?", (token, row["id"]))
        return row["id"]
    return db.execute("INSERT INTO event_media_roots(path,token) VALUES(?,?)",
                      (str(path), token)).lastrowid


def capacity(root, default):
    result = dict(media_path=root["path"], default_path=str(default), available=False,
                  available_bytes=None, total_bytes=None, error="")
    try:
        with bound_root(root) as fd:
            fs = os.fstatvfs(fd)
            unit = fs.f_frsize or fs.f_bsize
            free = fs.f_bavail * unit
            result.update(available_bytes=free, total_bytes=fs.f_blocks * unit)
            if free < MIN_FREE_BYTES:
                result["error"] = "事件存储空间不足"
                return result
            if fs.f_flag & os.ST_RDONLY or not os.access(".", os.W_OK | os.X_OK, dir_fd=fd):
                raise OSError(_OFFLINE)
            result["available"] = True
    except OSError:
        result["error"] = _OFFLINE
    return result


class EventStage:
    def __init__(self, root_fd, stage_fd, name, folder):
        self.root_fd, self.fd = root_fd, stage_fd
        self.name, self.folder = name, folder
        self.published = False

    def write(self, name, source):
        fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600, dir_fd=self.fd)
        with os.fdopen(fd, "w+b") as target:
            if isinstance(source, (bytes, bytearray, memoryview)):
                target.write(source)
            else:
                with open(source, "rb") as stream:
                    shutil.copyfileobj(stream, target)
            if name == "event.mp4":
                target.seek(0)
                head = target.read(32)
                if len(head) < 12 or head[4:8] != b"ftyp":
                    raise ValueError("需要已封存的 MP4 事件片段")
            target.flush()
            os.fsync(target.fileno())

    def publish(self):
        os.fsync(self.fd)
        os.rename(self.name, self.folder, src_dir_fd=self.root_fd, dst_dir_fd=self.root_fd)
        self.published = True
        os.fsync(self.root_fd)


@contextmanager
def writer_guard(data, *, recover=False):
    # Readers, new saves and a concurrent settings change remain independent.
    # Only recovery excludes in-flight writers from other service processes.
    with open(data / ".event-storage.lock", "a+b") as lock:
        flags = fcntl.LOCK_EX | fcntl.LOCK_NB if recover else fcntl.LOCK_SH
        try:
            fcntl.flock(lock, flags)
        except BlockingIOError:
            if not recover:
                raise
            yield False
        else:
            yield True


@contextmanager
def writable_root(root):
    try:
        with bound_root(root) as fd:
            fs = os.fstatvfs(fd)
            if fs.f_bavail * (fs.f_frsize or fs.f_bsize) < MIN_FREE_BYTES:
                raise OSError(errno.ENOSPC, "事件存储空间不足")
            yield fd
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, errno.EDQUOT):
            raise MediaStorageError(errno.ENOSPC, "事件存储空间不足") from exc
        raise MediaStorageError(errno.ENODEV, "事件存储目录不可用，请检查挂载和权限") from exc


def remove_uncommitted(root_fd, name):
    try:
        child = os.open(name, _DIRECTORY, dir_fd=root_fd)
    except FileNotFoundError:
        return
    try:
        entries = os.listdir(child)
        if any(entry != "event.mp4" and not re.fullmatch(r"(?:frame|crop)-[1-9][0-9]*\.jpg", entry)
               for entry in entries):
            raise OSError(errno.ENOTEMPTY, "目录含有不属于本事件的文件")
        for entry in entries:
            os.unlink(entry, dir_fd=child)
        os.fsync(child)
        os.rmdir(name, dir_fd=root_fd)
        os.fsync(root_fd)
    finally:
        os.close(child)


@contextmanager
def stage_event(root_fd, folder):
    name = ".event-stage-" + folder
    os.mkdir(name, 0o700, dir_fd=root_fd)
    stage_fd = os.open(name, _DIRECTORY, dir_fd=root_fd)
    try:
        yield EventStage(root_fd, stage_fd, name, folder)
    finally:
        os.close(stage_fd)


def open_evidence(root, folder, filename):
    with bound_root(root) as root_fd:
        event_fd = os.open(folder, _DIRECTORY, dir_fd=root_fd)
        try:
            fd = os.open(filename, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=event_fd)
        finally:
            os.close(event_fd)
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        os.close(fd)
        raise FileNotFoundError(filename)
    return os.fdopen(fd, "rb")
