"""Camera settings and their persisted visual detection plans."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4
from urllib.parse import parse_qsl, urlsplit

from transport_auto import probe_transport


def connection(url, transport):
    url = str(url or "").strip()
    address = urlsplit(url)
    if (
        address.scheme not in ("rtsp", "rtsps")
        or not address.hostname
        or len(url) > 2048
    ):
        raise ValueError("请输入完整 RTSP 视频流地址")
    if any(ord(c) < 32 for c in url) or transport not in ("auto", "tcp", "udp"):
        raise ValueError("视频源地址或传输方式无效")
    key = f"{address.scheme}://{address.hostname.lower()}:{address.port or 554}{address.path}?{address.query}"
    return url, hashlib.sha256(key.encode()).hexdigest()


def probe(url, transport="auto"):
    url, _ = connection(url, transport)
    return probe_transport(url, transport)


class Registry:
    def __init__(self, folder):
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = folder / "camera-tasks.sqlite3"
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            first_install = (
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cameras'"
                ).fetchone()
                is None
            )
            db.execute("""CREATE TABLE IF NOT EXISTS cameras (
                id TEXT PRIMARY KEY,name TEXT NOT NULL,url TEXT NOT NULL,stream_key TEXT UNIQUE NOT NULL,
                transport TEXT NOT NULL,codec TEXT NOT NULL,enabled INTEGER NOT NULL DEFAULT 1,
                detection_enabled INTEGER NOT NULL DEFAULT 1,
                task INTEGER, instruction TEXT, metadata TEXT NOT NULL DEFAULT '{}')""")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(cameras)")}
            if "detection_enabled" not in columns:
                db.execute("ALTER TABLE cameras ADD COLUMN detection_enabled INTEGER NOT NULL DEFAULT 1")
                # Preserve the old stop choice for analysis while restoring live view.
                db.execute("UPDATE cameras SET detection_enabled=enabled, enabled=1")
            if "task_plan" not in columns:
                db.execute("ALTER TABLE cameras ADD COLUMN task_plan TEXT")
            db.execute("CREATE TABLE IF NOT EXISTS rule_runtime(camera TEXT PRIMARY KEY, plan TEXT NOT NULL, state TEXT NOT NULL)")
            # An intentionally empty registry must survive a restart.
            if first_install and (folder / "camera.json").is_file():
                uri = json.loads((folder / "camera.json").read_text())["main_url"]
                _, key = connection(uri, "udp")
                db.execute(
                    "INSERT INTO cameras(id,name,url,stream_key,transport,codec) VALUES(?,?,?,?,?,?)",
                    ("office", "办公室", uri, key, "udp", "h264"),
                )
        os.chmod(self.path, 0o600)

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=12)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def all(self):
        with self.db() as db:
            return [dict(r) for r in db.execute("SELECT * FROM cameras ORDER BY rowid")]

    def get(self, cid):
        with self.db() as db:
            row = db.execute("SELECT * FROM cameras WHERE id=?", (cid,)).fetchone()
        if not row:
            raise ValueError("摄像头不存在")
        return dict(row)

    def add(self, name, url, transport, meta):
        url, key = connection(url, transport)
        name = str(name or "").strip()[:64]
        if not name:
            raise ValueError("请输入摄像头名称")
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT id FROM cameras WHERE stream_key=?", (key,)
            ).fetchone()
            if (
                not existing
                and db.execute("SELECT COUNT(*) FROM cameras").fetchone()[0] >= 8
            ):
                raise ValueError("最多可接入 8 路摄像头")
            cid = existing[0] if existing else "cam-" + uuid4().hex[:16]
            db.execute(
                """INSERT INTO cameras(id,name,url,stream_key,transport,codec,metadata) VALUES(?,?,?,?,?,?,?)
                ON CONFLICT(stream_key) DO UPDATE SET name=excluded.name,url=excluded.url,
                transport=excluded.transport,codec=excluded.codec,metadata=json_patch(cameras.metadata,excluded.metadata),enabled=1""",
                (cid, name, url, key, transport, meta["codec"], json.dumps(meta)),
            )
        return cid

    def identify_registered(self, url, identity):
        """Enrich a registered stream while preserving its name, task and status."""
        def stream_identity(value):
            addr = urlsplit(value)
            # ONVIF clients may request the same RTSP path with transport hints.
            query = sorted((k, v) for k, v in parse_qsl(addr.query, keep_blank_values=True)
                           if k.lower() != "transportmode")
            return (addr.scheme, addr.hostname, addr.port or 554, addr.path.rstrip("/"), query)

        desired = stream_identity(url)
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            for row in db.execute("SELECT id,name,url,metadata FROM cameras"):
                meta = json.loads(row["metadata"])
                if stream_identity(row["url"]) != desired:
                    continue
                meta["onvif"] = identity
                db.execute("UPDATE cameras SET metadata=? WHERE id=?", (json.dumps(meta), row["id"]))
                return {"id": row["id"], "name": row["name"]}

    def remove(self, cid):
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT name FROM cameras WHERE id=?", (cid,)).fetchone()
            if row is None:
                return None
            db.execute("DELETE FROM cameras WHERE id=?", (cid,))
            db.execute("DELETE FROM rule_runtime WHERE camera=?", (cid,))
            return row["name"]

    def remember_stream(self, cid, url, meta):
        # Retired sessions may report transport but never change device identity.
        meta = {k: v for k, v in meta.items() if k != "onvif"}
        with self.db() as db:
            db.execute(
                "UPDATE cameras SET transport=?, codec=?, metadata=json_patch(metadata, ?) WHERE id=? AND url=?",
                (meta["transport"], meta["codec"], json.dumps(meta), cid, url),
            )

    def enable(self, cid, enabled):
        self.get(cid)
        with self.db() as db:
            db.execute("UPDATE cameras SET enabled=? WHERE id=?", (int(enabled), cid))

    def set_detection(self, cid, enabled):
        with self.db() as db:
            if not db.execute(
                "UPDATE cameras SET detection_enabled=? WHERE id=?", (int(enabled), cid)
            ).rowcount:
                raise ValueError("摄像头不存在")

    def set_task(self, cid, active, instruction=None, limit=8, plan=None):
        if plan is not None:
            from task_plan import validate_plan
            plan = json.dumps(validate_plan(plan), ensure_ascii=False)
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT task FROM cameras WHERE id=?", (cid,)).fetchone()
            if row is None:
                raise ValueError("摄像头不存在")
            if instruction is None and row["task"] is None:
                raise ValueError("请先创建检测任务")
            if active and not row["task"]:
                running = db.execute(
                    "SELECT COUNT(*) FROM cameras WHERE task=1"
                ).fetchone()[0]
                if running >= int(limit):
                    raise ValueError(f"最多可同时启用 {limit} 路语义任务")
            db.execute(
                "UPDATE cameras SET task=?,instruction=COALESCE(?,instruction),task_plan=COALESCE(?,task_plan) WHERE id=?",
                (int(active), instruction, plan, cid),
            )
            if instruction is not None:
                db.execute("DELETE FROM rule_runtime WHERE camera=?", (cid,))

    def rule_checkpoint(self, cid, plan, state=None):
        signature = json.dumps(plan, sort_keys=True, ensure_ascii=False)
        with self.db() as db:
            if state is None:
                row = db.execute("SELECT state FROM rule_runtime WHERE camera=? AND plan=?", (cid, signature)).fetchone()
                return json.loads(row[0]) if row else None
            # Do not let a retired session recreate state for a deleted/replaced task.
            row = db.execute("SELECT task_plan FROM cameras WHERE id=? AND task IS NOT NULL", (cid,)).fetchone()
            if row and json.loads(row[0] or '{}') == plan:
                db.execute("INSERT OR REPLACE INTO rule_runtime VALUES(?,?,?)", (cid, signature, json.dumps(state)))

    def delete_task(self, cid):
        with self.db() as db:
            db.execute("DELETE FROM rule_runtime WHERE camera=?", (cid,))
            if not db.execute(
                "UPDATE cameras SET task=NULL,instruction=NULL,task_plan=NULL WHERE id=?", (cid,)
            ).rowcount:
                raise ValueError("摄像头不存在")
