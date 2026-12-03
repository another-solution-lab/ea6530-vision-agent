"""SQLite event gallery. Only explicitly saved event evidence is searchable."""

from contextlib import contextmanager
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
import time
import uuid

import numpy as np

import event_storage
from event_detector import image_vector
from event_description import VERSION as DESCRIPTION_VERSION, anchors_for, describe
from vector_corpus import VectorCorpus


def _unit(vector):
    a = np.asarray(vector, dtype="<f4").reshape(-1)
    length = float(np.linalg.norm(a)) if len(a) == 512 else 0
    if not math.isfinite(length) or length < 1e-10:
        raise ValueError("事件向量必须为有效的 512 维特征")
    return np.ascontiguousarray(a / length, dtype="<f4")


# Keep all semantics on the same saved frame/ROI; never combine one person's
# carton cue with an appearance score from a different piece of evidence.
_ATTRIBUTE_WEIGHT = 0.60
_COLOR = r"(?:深蓝|浅蓝|藏青|藏蓝|墨绿|军绿|浅灰|深灰|米白|卡其|深|浅|黑|白|红|蓝|绿|黄|橙|灰|紫|粉|棕|褐)(?:色)?"
_GARMENT = r"迷彩(?:制服|外套|上衣|服|衣)|短袖(?:上衣|衬衫|T恤)?|长袖(?:上衣|衬衫|T恤)?|卫衣|外套|上衣|夹克|衬衫|T恤|羽绒服|工作服|半身裙|连衣裙|短裙|长裙|裙子|长裤|短裤|裤子|帽子|衣服|制服"
_CLOTHING = re.compile(rf"(?P<color>{_COLOR})?(?:的)?(?P<garment>{_GARMENT})", re.I)
_SHORT_COLOR = re.compile(rf"(?P<color>{_COLOR})衣(?=[男女人士的，。或]|$)")
_WORN_COLOR = re.compile(rf"(?:穿着|穿)(?P<color>{_COLOR})(?=的?[男女人士]|[，。]|$)")
_WORN_CAMO = re.compile(r"(?:穿着|身着|穿)迷彩(?=的?[男女人士]|拿|抱|在|[，。]|$)")
_CLAUSE = re.compile(r"[，。；、,;]|而是|但是|但|而")
_NEGATED = re.compile(r"不要|排除|没有|并非|不是|不穿|不戴|没穿|没戴|非")


def clothing_terms(text):
    """Extract positive appearance phrases explicitly present in the query."""
    terms = []
    for clause in _CLAUSE.split(text):
        camo = _WORN_CAMO.search(clause)
        if (
            camo
            and not _NEGATED.search(clause[: camo.start()])
            and "迷彩服" not in terms
        ):
            terms.append("迷彩服")
        for pattern in (_CLOTHING, _SHORT_COLOR, _WORN_COLOR):
            for match in pattern.finditer(clause):
                if _NEGATED.search(clause[: match.start()]):
                    continue
                garment = match.groupdict().get("garment") or "衣服"
                color = match["color"] or ""
                if color and not color.endswith("色"):
                    color += "色"
                if not color and garment == "衣服":
                    continue
                term = color + garment
                if term not in terms:
                    terms.append(term)
    return terms[:4]


class EventStore:
    def __init__(self, data_dir, clip):
        self.data = Path(data_dir).resolve()
        self.media = self.data / "media" / "events"
        self.data.mkdir(parents=True, exist_ok=True)
        # The legacy periodic-frame corpus uses a different database and schema.
        self.dbfile = self.data / "event_library.sqlite3"
        self.clip = clip
        raw_clip = getattr(clip, "raw", clip)
        self.embedding_model_id = getattr(raw_clip, "model_id", None)
        self._description_anchors = anchors_for(clip)
        self.text_vector = lru_cache(maxsize=64)(lambda text: _unit(clip.text(text)))
        with self.db() as db:
            self._bind_embedding_model(db)
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, folder TEXT UNIQUE NOT NULL, camera_id TEXT NOT NULL,
                camera_name TEXT NOT NULL, source_kind TEXT NOT NULL,
                start REAL NOT NULL, end REAL NOT NULL, peak REAL NOT NULL,
                start_offset REAL NOT NULL, end_offset REAL NOT NULL, peak_offset REAL NOT NULL,
                state TEXT NOT NULL, reason TEXT NOT NULL, scores TEXT NOT NULL, thresholds TEXT NOT NULL,
                peak_file TEXT NOT NULL, media_start_offset REAL, media_end_offset REAL, UNIQUE(camera_id,start,end));
            CREATE INDEX IF NOT EXISTS event_camera_time ON events(camera_id,start);
            CREATE TABLE IF NOT EXISTS evidence (
                id INTEGER PRIMARY KEY, event INTEGER NOT NULL REFERENCES events ON DELETE CASCADE,
                file TEXT NOT NULL, timestamp REAL NOT NULL, offset REAL NOT NULL, vec BLOB NOT NULL,
                roi BLOB, box TEXT, scores TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS evidence_event ON evidence(event);
            CREATE TABLE IF NOT EXISTS event_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event INTEGER NOT NULL REFERENCES events ON DELETE CASCADE,
                type TEXT NOT NULL, time REAL NOT NULL, payload TEXT NOT NULL,
                UNIQUE(event,type));
            CREATE INDEX IF NOT EXISTS alert_trigger_time ON event_alerts(time DESC,id DESC);
            CREATE TABLE IF NOT EXISTS event_media_roots (
                id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, token TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS event_media_settings (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                root_id INTEGER NOT NULL REFERENCES event_media_roots);
            CREATE TABLE IF NOT EXISTS event_media_pending (
                folder TEXT PRIMARY KEY, root_id INTEGER NOT NULL REFERENCES event_media_roots);
            CREATE TABLE IF NOT EXISTS event_description_progress (
                version INTEGER PRIMARY KEY, next_id INTEGER NOT NULL);
            """)
            db.execute("BEGIN IMMEDIATE")
            # Existing evidence stays available on disk; only the retired automatic
            # insertion and unfinished work are disabled. An older release may
            # reinstall its trigger when explicitly rolled back.
            db.execute("DROP TRIGGER IF EXISTS visual_on_new_alert")
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='visual_items'").fetchone():
                db.execute("UPDATE visual_items SET state='cancelled' WHERE state IN ('queued','running')")
            cols = {entry[1] for entry in db.execute("PRAGMA table_info(events)")}
            for name in ("media_start_offset", "media_end_offset"):
                if name not in cols:
                    db.execute("ALTER TABLE events ADD COLUMN " + name + " REAL")
            if "event_type" not in cols:
                db.execute(
                    "ALTER TABLE events ADD COLUMN event_type TEXT NOT NULL DEFAULT 'parcel'"
                )
                db.execute("""INSERT INTO event_alerts(event,type,time,payload)
                    SELECT id,'parcel',peak,'{}' FROM events WHERE source_kind!='sample' ORDER BY peak,id""")
            if "media_root_id" not in cols:
                db.execute("ALTER TABLE events ADD COLUMN media_root_id INTEGER REFERENCES event_media_roots")
            if not db.execute("SELECT 1 FROM event_media_settings").fetchone():
                default_id = event_storage.register_root(db, self.media, bootstrap=True)
                db.execute("INSERT INTO event_media_settings VALUES(1,?)", (default_id,))
            if "description_data" not in cols:
                db.execute("ALTER TABLE events ADD COLUMN description_data TEXT")
            if "description_version" not in cols:
                db.execute(
                    "ALTER TABLE events ADD COLUMN description_version INTEGER NOT NULL DEFAULT 0"
                )
            cols = {entry[1] for entry in db.execute("PRAGMA table_info(evidence)")}
            if "model_crop_file" not in cols:
                db.execute("ALTER TABLE evidence ADD COLUMN model_crop_file TEXT")
            db.execute(
                """INSERT OR IGNORE INTO event_description_progress(version,next_id)
                          VALUES(?,(SELECT COALESCE(MAX(id),0) FROM events))""",
                (DESCRIPTION_VERSION,),
            )
            pending = db.execute(
                "SELECT next_id FROM event_description_progress WHERE version=?",
                (DESCRIPTION_VERSION,),
            ).fetchone()[0]
        self._recover_media()
        self.vector_corpus=VectorCorpus(self.db)
        self._description_worker = None
        if pending:
            self._description_worker = threading.Thread(
                target=self._backfill_descriptions, daemon=True
            )
            self._description_worker.start()

    def _bind_embedding_model(self, db):
        """Require an offline reindex before querying a different embedding space."""
        model = self.embedding_model_id
        if not isinstance(model, str) or not model:
            return
        db.execute("""CREATE TABLE IF NOT EXISTS event_embedding_profile (
            singleton INTEGER PRIMARY KEY CHECK(singleton=1),
            model_id TEXT NOT NULL, updated_at REAL NOT NULL)""")
        row = db.execute("SELECT model_id FROM event_embedding_profile WHERE singleton=1").fetchone()
        if row:
            if row[0] != model:
                raise RuntimeError("事件向量模型与当前编码器不一致，请先完成历史事件重新编码。")
            return
        has_table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='evidence'").fetchone()
        has_vectors = has_table and db.execute("SELECT 1 FROM evidence LIMIT 1").fetchone()
        if has_vectors and model != "cnclip-round3-s11-2":
            raise RuntimeError("历史事件尚未标记编码模型，请先完成历史事件重新编码。")
        db.execute("INSERT INTO event_embedding_profile VALUES(1,?,?)", (model, time.time()))

    def _save_description(self, db, eid, evidence):
        data = describe(evidence, self._description_anchors)
        db.execute(
            "UPDATE events SET description_data=?, description_version=? WHERE id=?",
            (
                json.dumps(
                    data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ),
                DESCRIPTION_VERSION,
                eid,
            ),
        )

    def _backfill_descriptions(self):
        # The durable cursor bounds work on every start and across multiple app processes.
        while True:
            time.sleep(0.25)
            with self.db() as db:
                db.execute("BEGIN IMMEDIATE")
                ceiling = db.execute(
                    "SELECT next_id FROM event_description_progress WHERE version=?",
                    (DESCRIPTION_VERSION,),
                ).fetchone()[0]
                if not ceiling:
                    return
                batch = db.execute(
                    "SELECT id,description_version FROM events WHERE id<=? ORDER BY id DESC LIMIT 2",
                    (ceiling,),
                ).fetchall()
                for row in batch:
                    if row["description_version"] == DESCRIPTION_VERSION:
                        continue
                    evidence = [
                        dict(
                            offset=f["offset"],
                            vector=f["vec"],
                            roi_vector=f["roi"],
                            model_crop=f["model_crop_file"],
                            roi_box=json.loads(f["box"] or "null"),
                            scores=json.loads(f["scores"]),
                        )
                        for f in db.execute(
                            "SELECT offset,vec,roi,model_crop_file,box,scores FROM evidence WHERE event=? ORDER BY offset",
                            (row["id"],),
                        )
                    ]
                    self._save_description(db, row["id"], evidence)
                next_id = batch[-1]["id"] - 1 if len(batch) == 2 else 0
                db.execute(
                    "UPDATE event_description_progress SET next_id=? WHERE version=?",
                    (next_id, DESCRIPTION_VERSION),
                )
                if not next_id:
                    return

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.dbfile, timeout=20)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def _active_root(self):
        with self.db() as db:
            return db.execute("SELECT r.* FROM event_media_roots r JOIN event_media_settings s "
                              "ON r.id=s.root_id WHERE s.singleton=1").fetchone()

    def _recover_media(self):
        # Only explicitly reserved, uncommitted UUIDs are eligible for removal.
        with event_storage.writer_guard(self.data, recover=True) as acquired:
            if not acquired:
                return
            with self.db() as db:
                pending = db.execute("SELECT p.folder,r.* FROM event_media_pending p "
                                     "JOIN event_media_roots r ON r.id=p.root_id").fetchall()
                for row in pending:
                    folder = row["folder"]
                    if not re.fullmatch(r"[0-9a-f]{32}", folder):
                        continue
                    try:
                        with event_storage.bound_root(row) as root_fd:
                            event_storage.remove_uncommitted(root_fd, ".event-stage-" + folder)
                            event_storage.remove_uncommitted(root_fd, folder)
                    except OSError:
                        continue  # The original disk may be attached again on a later start.
                    db.execute("DELETE FROM event_media_pending WHERE folder=?", (folder,))

    @contextmanager
    def _staged_event(self, folder):
        # The reservation survives a power loss on either side of the final rename.
        with event_storage.writer_guard(self.data):
            root = self._active_root()
            with event_storage.writable_root(root) as root_fd:
                with self.db() as db:
                    db.execute("INSERT INTO event_media_pending VALUES(?,?)", (folder, root["id"]))
                clean = True
                try:
                    with event_storage.stage_event(root_fd, folder) as stage:
                        yield root, stage
                        clean = not stage.published
                finally:
                    if clean:
                        for name in (".event-stage-" + folder, folder):
                            event_storage.remove_uncommitted(root_fd, name)
                        with self.db() as db:
                            db.execute("DELETE FROM event_media_pending WHERE folder=?", (folder,))

    def storage_settings(self):
        return event_storage.capacity(self._active_root(), self.media)

    def set_media_path(self, path, selection_id=None):
        path = event_storage.requested_path(path, resolve_links=selection_id is None)
        try:
            with self.db() as db:
                db.execute("BEGIN IMMEDIATE")
                root_id = event_storage.register_root(db, path, selection_id=selection_id)
                root = db.execute("SELECT * FROM event_media_roots WHERE id=?", (root_id,)).fetchone()
                settings = event_storage.capacity(root, self.media)
                if settings["available_bytes"] is None:
                    raise ValueError(settings["error"])
                db.execute("UPDATE event_media_settings SET root_id=? WHERE singleton=1", (root_id,))
        except OSError as exc:
            if selection_id is not None:
                raise ValueError("所选目录已无法使用，请检查挂载和权限后重新选择") from exc
            raise ValueError("无法使用该存储目录，请检查挂载、权限和剩余空间") from exc
        return settings

    def save_event(self, camera_id, event, clip_path, image_path=None):
        """Atomically publish the supplied clip and event JPEGs. Return a numeric ID.

        clip_path is a finalized MP4 path or its bytes. Optional image_path is
        an alternate source overview for legacy callers.
        """
        evidence = sorted(event["evidence"], key=lambda r: r["offset"])
        event_type = event.get("event_type", "parcel")
        if event_type not in ("motion", "parcel", "semantic") or not evidence:
            raise ValueError("事件类型或证据无效")
        if event_type in ("parcel", "semantic") and len({r["offset"] for r in evidence}) < 2:
            raise ValueError("至少需要两个不同时刻的事件证据")
        camera_id = str(camera_id).strip()
        if not camera_id:
            raise ValueError("需要摄像头标识")
        times = tuple(
            float(event[k])
            for k in (
                "start",
                "end",
                "peak",
                "start_offset",
                "end_offset",
                "peak_offset",
            )
        )
        if not all(map(math.isfinite, times)) or not (
            times[0] <= times[2] <= times[1] and times[3] <= times[5] <= times[4]
        ):
            raise ValueError("事件时刻无效")
        folder = uuid.uuid4().hex
        # A save that overlaps a settings change keeps its original root for every file.
        with self._staged_event(folder) as (root, stage):
            stage.write("event.mp4", clip_path)
            rows = []
            peak_index = min(
                range(len(evidence)),
                key=lambda i: abs(evidence[i]["offset"] - times[5]),
            )
            for i, row in enumerate(evidence):
                filename = f"frame-{i + 1}.jpg"
                if (
                    "model_crop" not in row
                    and i == peak_index
                    and image_path is not None
                ):
                    stage.write(filename, image_path)
                else:
                    stage.write(filename, row["jpeg"])
                roi = row.get("roi_vector")
                crop_file = None
                if row.get("model_crop") is not None:
                    crop_file = f"crop-{i + 1}.jpg"
                    stage.write(crop_file, row["model_crop"])
                rows.append(
                    (
                        filename,
                        float(row["timestamp"]),
                        float(row["offset"]),
                        _unit(row["vector"]).tobytes(),
                        None if roi is None else _unit(roi).tobytes(),
                        json.dumps(row.get("roi_box")),
                        json.dumps(row["scores"], allow_nan=False),
                        crop_file,
                    )
                )
            with self.db() as db:
                db.execute("BEGIN IMMEDIATE")
                if event.get("source_kind") == "sample":
                    # Replaying the same embedded media must not multiply identical search hits.
                    existing = db.execute(
                        "SELECT id FROM events WHERE camera_id=? AND source_kind='sample' "
                        "AND start_offset=? AND end_offset=?",
                        (camera_id, times[3], times[4]),
                    ).fetchone()
                else:
                    existing = db.execute(
                        "SELECT id FROM events WHERE camera_id=? AND start=? AND end=?",
                        (camera_id, times[0], times[1]),
                    ).fetchone()
                if existing is not None:
                    for alert in event.get("alerts", []):
                        self._insert_alert(db, existing["id"], alert)
                    return existing["id"]
                eid = db.execute(
                    "INSERT INTO events(folder,camera_id,camera_name,source_kind,start,end,peak,start_offset,"
                    "end_offset,peak_offset,state,reason,scores,thresholds,peak_file,media_start_offset,media_end_offset,event_type,media_root_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        folder,
                        camera_id,
                        str(event.get("camera_name") or camera_id),
                        str(event.get("source_kind", "unknown")),
                        *times,
                        event["state"],
                        event["reason"],
                        json.dumps(event["scores"], allow_nan=False),
                        json.dumps(event["thresholds"], allow_nan=False),
                        rows[peak_index][0],
                        event.get("media_start_offset"),
                        event.get("media_end_offset"),
                        event_type,
                        root["id"],
                    ),
                ).lastrowid
                alerts = event.get("alerts", [])
                if event_type == "parcel" and not alerts:
                    alerts = [
                        dict(type="parcel", time=times[2], scores=event["scores"])
                    ]
                for alert in alerts:
                    self._insert_alert(db, eid, alert)
                db.executemany(
                    "INSERT INTO evidence(event,file,timestamp,offset,vec,roi,box,scores,model_crop_file) "
                    "VALUES(?,?,?,?,?,?,?,?,?)",
                    [(eid, *r) for r in rows],
                )
                self._save_description(db, eid, evidence)
                db.execute("DELETE FROM event_media_pending WHERE folder=?", (folder,))
                stage.publish()
            return eid

    @staticmethod
    def _insert_alert(db, eid, alert):
        if alert["type"] not in ("parcel", "semantic") or not math.isfinite(float(alert["time"])):
            raise ValueError("事件告警无效")
        if alert["type"] == "semantic" and not (
            isinstance(alert.get("label"), str) and 0 < len(alert["label"]) <= 80
        ):
            raise ValueError("语义告警缺少任务名称")
        db.execute(
            "INSERT INTO event_alerts(event,type,time,payload) VALUES(?,?,?,?) "
            "ON CONFLICT(event,type) DO NOTHING",
            (
                eid,
                alert["type"],
                float(alert["time"]),
                json.dumps(alert, allow_nan=False),
            ),
        )

    @staticmethod
    def _alert(row):
        payload = json.loads(row["payload"])
        payload.pop("review", None)
        return dict(
            payload,
            alert_id=row["id"],
            event_id=row["event"],
            camera_id=row["camera_id"],
            camera_name=row["camera_name"],
            type=row["type"],
            time=row["time"],
            title=(("" if payload["label"].startswith("疑似") else "疑似") + payload["label"]) if row["type"] == "semantic" else "疑似有人抱纸箱",
            state="pending",
        )

    _alert_query = """SELECT a.*,e.camera_id,e.camera_name FROM event_alerts a
                      JOIN events e ON e.id=a.event WHERE e.source_kind!='sample'"""

    def attach_alert(self, camera_id, alert):
        """A late alert receives its own durable ID even if its motion clip already exists."""
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT id FROM events WHERE camera_id=? AND start=? AND event_type='motion'",
                (camera_id, float(alert["motion_start"])),
            ).fetchone()
            if row is None:
                return None
            self._insert_alert(db, row["id"], alert)
            result = db.execute(
                self._alert_query + " AND a.event=? AND a.type=?",
                (row["id"], alert["type"]),
            ).fetchone()
            return self._alert(result) if result else None

    def list_alerts(self, after_id=None, limit=100):
        with self.db() as db:
            if after_id is None:
                sql, params = self._alert_query + " ORDER BY a.id DESC LIMIT ?", ()
            else:
                sql, params = (
                    self._alert_query + " AND a.id>? ORDER BY a.id LIMIT ?",
                    (max(0, int(after_id)),),
                )
            return [
                self._alert(r)
                for r in db.execute(sql, (*params, max(1, min(int(limit), 250))))
            ]

    def alert_history(self, limit=20, before_time=None, before_id=None):
        size = max(1, min(int(limit), 100))
        if (before_time is None) != (before_id is None):
            raise ValueError("翻页需要同时提供告警时间和编号")
        sql, params = self._alert_query, ()
        if before_time is not None:
            timestamp, alert_id = float(before_time), int(before_id)
            if not math.isfinite(timestamp) or not 1 <= alert_id <= 2**63 - 1:
                raise ValueError("告警翻页位置无效")
            # A late alert can have a larger durable ID and an older trigger time.
            sql += " AND (a.time, a.id) < (?, ?)"
            params = (timestamp, alert_id)
        with self.db() as db:
            rows = db.execute(sql + " ORDER BY a.time DESC, a.id DESC LIMIT ?",
                              (*params, size + 1)).fetchall()
        return {"items": [self._alert(row) for row in rows[:size]], "has_more": len(rows) > size}

    def _event(self, row, db, alerts=None):
        prefix = "/media/events/" + row["folder"] + "/"
        if alerts is None:
            alerts = [
                self._alert(r)
                for r in db.execute(
                    self._alert_query + " AND a.event=? ORDER BY a.id", (row["id"],)
                )
            ]
        description = (
            json.loads(row["description_data"]) if row["description_data"] else None
        )
        if not description:
            span = round(row["end_offset"] - row["start_offset"], 2)
            description = dict(
                description=(
                    f"画面发生变化，事件证据跨度 {span:g} 秒。"
                    if span
                    else "采样画面发生变化。"
                ),
                description_evidence=dict(
                    version=0,
                    method="event_interval",
                    observations=None,
                    span_seconds=span,
                    motion_peak=None,
                    activity_region=None,
                    labels=[],
                ),
            )
        return dict(
            **description,
            id=row["id"],
            camera_id=row["camera_id"],
            camera_name=row["camera_name"],
            source_kind=row["source_kind"],
            event_type=row["event_type"],
            title=("移动事件" if row["event_type"] == "motion" else
                   "语义事件" if row["event_type"] == "semantic" else "疑似有人抱纸箱"),
            has_alert=bool(alerts),
            alerts=alerts,
            state=row["state"],
            reason=row["reason"],
            time=row["peak"],
            start=row["start"],
            end=row["end"],
            peak=row["peak"],
            peak_offset=row["peak_offset"],
            start_offset=row["start_offset"],
            end_offset=row["end_offset"],
            media_start_offset=row["media_start_offset"],
            media_end_offset=row["media_end_offset"],
            seek=(
                max(0.0, row["peak_offset"] - row["media_start_offset"])
                if row["media_start_offset"] is not None
                else 0.0
            ),
            image=prefix + row["peak_file"],
            video=prefix + "event.mp4",
            scores=json.loads(row["scores"]),
            thresholds=json.loads(row["thresholds"]),
        )

    @staticmethod
    def _filters(camera_id, start_ts, end_ts, event_type):
        clauses = ["e.source_kind!='sample'"]
        params = []
        if camera_id:
            clauses.append("e.camera_id=?")
            params.append(camera_id)
        start = None if start_ts is None else float(start_ts)
        end = None if end_ts is None else float(end_ts)
        if any(x is not None and not math.isfinite(x) for x in (start, end)) or (
            start is not None and end is not None and end <= start
        ):
            raise ValueError("查询时间区间无效")
        if start is not None:
            clauses.append("e.end>=?")
            params.append(start)
        if end is not None:
            clauses.append("e.start<?")
            params.append(end)
        if event_type == "parcel":
            clauses.append(
                "EXISTS(SELECT 1 FROM event_alerts a WHERE a.event=e.id AND a.type='parcel')"
            )
        elif event_type in ("motion", "semantic"):
            clauses.append("e.event_type=?")
            params.append(event_type)
        elif event_type not in (None, ""):
            raise ValueError("不支持的事件类型")
        return " AND ".join(clauses), params

    def list_events(
        self, camera_id="", limit=200, start_ts=None, end_ts=None, event_type=None
    ):
        where, params = self._filters(camera_id, start_ts, end_ts, event_type)
        with self.db() as db:
            rows = db.execute(
                "SELECT e.* FROM events e WHERE "
                + where
                + " ORDER BY e.peak DESC,e.id DESC LIMIT ?",
                (*params, max(1, int(limit))),
            ).fetchall()
            return [self._event(row, db) for row in rows]

    def visible_folder(self, folder):
        with self.db() as db:
            return (
                db.execute(
                    "SELECT 1 FROM events WHERE folder=? AND source_kind!='sample'",
                    (folder,),
                ).fetchone()
                is not None
            )

    def _media_location(self, folder, filename):
        if (any(not isinstance(name, str) or not name or name in (".", "..")
                or "/" in name or "\\" in name or any(ord(c) < 32 for c in name)
                for name in (folder, filename)) or Path(filename).suffix not in (".jpg", ".mp4")):
            raise FileNotFoundError("事件素材不存在")
        with self.db() as db:
            # Older rows predate selectable storage and live under the original media directory.
            root = db.execute("""SELECT r.* FROM events e JOIN event_media_roots r
                ON r.id=COALESCE(e.media_root_id,(SELECT id FROM event_media_roots WHERE path=?))
                WHERE e.folder=? AND e.source_kind!='sample' AND
                (?='event.mp4' OR ?=e.peak_file OR EXISTS(SELECT 1 FROM evidence f WHERE f.event=e.id
                    AND (?=f.file OR ?=f.model_crop_file)))""",
                (str(self.media), folder, filename, filename, filename, filename)).fetchone()
        if root is None:
            raise FileNotFoundError("事件素材不存在")
        return root

    def _open_media(self, root, folder, filename):
        try:
            return event_storage.open_evidence(root, folder, filename)
        except OSError as exc:
            raise FileNotFoundError("事件素材不可用") from exc

    def open_media_file(self, folder, filename):
        root = self._media_location(folder, filename)
        return self._open_media(root, folder, filename)

    def media_file(self, folder, filename):
        root = self._media_location(folder, filename)
        with self._open_media(root, folder, filename):
            return Path(root["path"]) / folder / filename

    def detail(self, event_id):
        with self.db() as db:
            row = db.execute(
                "SELECT * FROM events WHERE source_kind!='sample' AND id=?",
                (int(event_id),),
            ).fetchone()
            if row is None:
                raise ValueError("事件不存在")
            result = self._event(row, db)
            prefix = "/media/events/" + row["folder"] + "/"
            result["evidence"] = [
                dict(
                    id=e["id"],
                    image=prefix + e["file"],
                    model_image=prefix + (e["model_crop_file"] or e["file"]),
                    indexed_regions=(
                        ["motion_roi"]
                        if e["model_crop_file"]
                        else ["frame", "motion_roi"]
                        if e["legacy_roi"]
                        else ["frame"]
                    ),
                    timestamp=e["timestamp"],
                    offset=e["offset"],
                    roi_box=json.loads(e["box"]),
                    scores=json.loads(e["scores"]),
                    seek=(
                        max(0.0, e["offset"] - row["media_start_offset"])
                        if row["media_start_offset"] is not None
                        else 0.0
                    ),
                )
                for e in db.execute(
                    "SELECT id,file,timestamp,offset,box,scores,model_crop_file,roi IS NOT NULL legacy_roi "
                    "FROM evidence WHERE event=? ORDER BY offset",
                    (event_id,),
                )
            ]
            result["frames"] = result["evidence"]
        return result

    def search(
        self,
        text="",
        image=None,
        limit=12,
        camera_id="",
        start_ts=None,
        end_ts=None,
        event_type=None,
    ):
        """Compatibility path for direct callers requesting complete event rows."""
        limit = max(1, min(int(limit), 100))
        if image is None and not str(text).strip():
            where, params = self._filters(camera_id, start_ts, end_ts, event_type)
            if not (
                camera_id or start_ts is not None or end_ts is not None or event_type
            ):
                raise ValueError("请输入搜索内容或上传图片")
            hits = self.list_events(camera_id, limit, start_ts, end_ts, event_type)
            with self.db() as db:
                count = db.execute(
                    "SELECT count(*) FROM events e WHERE " + where, params
                ).fetchone()[0]
            return dict(
                hits=hits,
                candidates=count,
                query="",
                metric=None,
                attributes=[],
                filters=dict(
                    camera_id=camera_id,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    event_type=event_type,
                ),
                ranking={"method": "chronological"},
            )
        result = self.search_candidates(
            text, image, camera_id, start_ts, end_ts, event_type
        )
        result["hits"] = self.ranking_hits(result["hits"][:limit])
        return result

    def ranking_hits(self, candidates):
        """Hydrate only the requested frozen candidates, retaining their exact evidence and order."""
        if not candidates:
            return []
        detailed = {}
        evidence_offsets={}
        with self.db() as db:
            db.execute("BEGIN")
            for pos in range(0, len(candidates), 400):
                ids = [c["id"] for c in candidates[pos : pos + 400]]
                marks = ",".join("?" for _ in ids)
                for row in db.execute(f'SELECT event,file,offset FROM evidence WHERE event IN ({marks})',ids):
                    evidence_offsets[(row['event'],row['file'])]=row['offset']
                alerts = {}
                for row in db.execute(
                    self._alert_query + f" AND a.event IN ({marks}) ORDER BY a.id", ids
                ):
                    alerts.setdefault(row["event"], []).append(self._alert(row))
                for row in db.execute(
                    f"SELECT * FROM events WHERE source_kind!='sample' AND id IN ({marks})",
                    ids,
                ):
                    detailed[row["id"]] = self._event(
                        row, db, alerts.get(row["id"], [])
                    )
        hits = []
        for candidate in candidates:
            event = detailed.get(candidate["id"])
            if event is not None:
                hit = {**event, **candidate}
                if hit.get('matched_offset')is None:
                    hit['matched_offset']=evidence_offsets.get((hit['id'],hit.get('matched_evidence_file')),event['peak_offset'])
                if hit["media_start_offset"] is not None:
                    hit["matched_seek"] = max(
                        0.0, hit["matched_offset"] - hit["media_start_offset"]
                    )
                hits.append(hit)
        return hits

    def search_candidates(
        self,
        text="",
        image=None,
        camera_id="",
        start_ts=None,
        end_ts=None,
        event_type=None,
        include_alternates=False,
    ):
        """Freeze one full filtered CLIP ranking with the original winning frame/ROI per event."""
        started=time.monotonic()
        where, params = self._filters(camera_id, start_ts, end_ts, event_type)
        if image is None:
            text = str(text).strip()
            if not text:
                raise ValueError("请输入搜索内容或上传图片")
            query = self.text_vector(text)
        else:
            query = _unit(image_vector(self.clip, image))
        terms = clothing_terms(text) if image is None else []
        attributes = (
            np.stack([self.text_vector(term) for term in terms]) if terms else None
        )
        weight = _ATTRIBUTE_WEIGHT if terms else 0.0
        encoded_at=time.monotonic()
        winners = {}
        frame_choices = {} if include_alternates else None
        sharp_files = {}
        if include_alternates:
            with self.db() as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='event_structured'").fetchone():
                    sharp_files={r['event_id']:r['best_file'] for r in db.execute('SELECT event_id,best_file FROM event_structured')}
        best_raw = {}
        # A motion interval can cross midnight. Rank it with an observation
        # from inside the selected period, even if its earlier picture scores higher.
        if start_ts is not None:
            where += " AND f.timestamp>=?"
            params.append(float(start_ts))
        if end_ts is not None:
            where += " AND f.timestamp<?"
            params.append(float(end_ts))
        corpus,metadata=self.vector_corpus.get()
        indices=np.arange(len(metadata))
        if camera_id or start_ts is not None or end_ts is not None or event_type:
            with self.db()as db:
                allowed={r[0]for r in db.execute('SELECT f.id FROM events e JOIN evidence f ON e.id=f.event WHERE '+where,params)}
            indices=np.array([i for i,r in enumerate(metadata)if r['evidence_id']in allowed],dtype=np.int64)
        # Score persisted snapshots in bounded batches. SQLite is consulted for
        # new rows and explicit mutations, not every historical vector on every query.
        for start in range(0,len(indices),512):
            selected=indices[start:start+512];matrix=corpus[selected]
            raw_scores=np.clip(matrix@query,-1.,1.)
            attr_scores=np.mean(matrix@attributes.T,axis=1)if terms else None
            for n,index in enumerate(selected):
                row=metadata[index];region=row['region'];match_file=row['match_file']
                eid=row['event'];prefix='/media/events/'+row['folder']+'/'
                raw=float(raw_scores[n])
                best_raw[eid] = max(raw, best_raw.get(eid, -1.0))
                attr = float(attr_scores[n]) if terms else None
                rank = (1 - weight) * raw + weight * attr if terms else raw
                if frame_choices is not None:
                    choices = frame_choices.setdefault(eid, {})
                    frame = prefix + row['file']
                    if rank > choices.get(frame, (-2., 0))[0]:
                        choices[frame] = (rank, row['offset'])

                if eid in winners and rank <= winners[eid]["rank_score"]:
                    continue
                winners[eid] = dict(
                    id=eid,
                    camera_id=row["camera_id"],
                    score=raw,
                    rank_score=rank,
                    attribute_score=attr,
                    match_region=region,
                    matched_image_region="motion_roi"
                    if row["model_crop_file"]
                    else "frame",
                    matched_source_image=prefix + row["file"],
                    matched_offset=row["offset"],
                    matched_roi_box=(
                        json.loads(row["box"]) if region == "motion_roi" else None
                    ),
                    matched_image=prefix + match_file,
                )
        results = sorted(
            winners.values(), key=lambda c: (c["rank_score"], c["id"]), reverse=True
        )
        for clip_rank, item in enumerate(results, 1):
            if frame_choices is not None:
                choices=frame_choices[item['id']]
                ordered=sorted(choices,key=lambda image:choices[image],reverse=True)
                selected=[ordered[0]]
                sharp=next((image for image in ordered if image.endswith('/'+sharp_files.get(item['id'],'!'))),None)
                if sharp and sharp not in selected:selected.append(sharp)
                farthest=max(ordered,key=lambda image:abs(choices[image][1]-choices[ordered[0]][1]))
                if farthest not in selected:selected.append(farthest)
                for image in ordered:
                    if image not in selected:selected.append(image)
                    if len(selected)>=4:break
                item['deep_frames']=[dict(image=image,offset=choices[image][1]) for image in selected[:4]]
            item.update(
                best_raw_score=best_raw[item["id"]],
                clip_rank=clip_rank,
                clip_score=item["rank_score"],
            )
        return dict(
            hits=results,
            candidates=len(winners),
            query=text if image is None else "",
            filters=dict(
                camera_id=camera_id,
                start_ts=start_ts,
                end_ts=end_ts,
                event_type=event_type,
            ),
            metric="cosine",
            attributes=terms,
            timings={"query_encoding_ms":round((encoded_at-started)*1000,1),
                     "vector_ranking_ms":round((time.monotonic()-encoded_at)*1000,1)},
            ranking=dict(
                method="same_region_attribute_fusion" if terms else "raw_cosine",
                raw_weight=1 - weight,
                attribute_weight=weight,
            ),
        )
