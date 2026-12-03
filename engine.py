"""Single-source local semantic index, temporal events and evidence review."""

import json
import math
import os
import queue
import re
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import event_notifications
from clip_backend import ClipBackend
from clip_runtime.temporal_evidence import RELATION
from language_backend import LanguageBackend, SUMMARY_VERSION
from media_runtime.retention import prune_unindexed_segments
from media_runtime.spool import buffered_live_frames
from PIL import Image
from semantic_basics import BasicSemantics, CONCEPTS
from video_pipeline import iter_frames

ROOT = Path(__file__).resolve().parent
SAMPLES = {
    "indoor": ("室内活动", "indoor.mp4"),
    "delivery": ("门口投递", "delivery.mp4"),
}
PRESET = Path(os.getenv("DEMO_CAMERA_CONFIG", ROOT / "private/camera.json"))
TZ = timezone(timedelta(hours=8))


def unit(values):
    x = np.asarray(values, dtype="<f4").reshape(-1)
    norm = np.linalg.norm(x)
    if x.size != 512 or not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("编码器返回了无效的 512 维向量")
    return x / norm


def clean_number(raw, low, high, name):
    x = float(raw)
    if not math.isfinite(x) or not low <= x <= high:
        raise ValueError(f"{name}须在 {low} 到 {high} 之间")
    return x


def clock_range(period):
    today = datetime.now(TZ).replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "today":
        return today.timestamp(), (today + timedelta(days=1)).timestamp()
    if period == "yesterday":
        return (today - timedelta(days=1)).timestamp(), today.timestamp()
    if period == "hour":
        return time.time() - 3600, time.time() + 1
    return None


class Engine:
    def __init__(self, data):
        self.data = Path(data).resolve()
        self.media = self.data / "media"
        self.media.mkdir(parents=True, exist_ok=True)
        self.dbfile = self.data / "semantic.sqlite3"
        new_index = not self.dbfile.exists()
        self.clip = ClipBackend()
        self.language = LanguageBackend()
        self.lock = threading.RLock()
        self.rule_lock = threading.RLock()
        self.review_lock = threading.Lock()
        self.compute = threading.RLock()
        self.review_queue = queue.Queue(maxsize=16)
        self.stop = threading.Event()
        self.job = {"status": "idle"}
        self.buffer_live = os.environ.get("DEMO_BUFFER_LIVE", "1") != "0"
        self.cache = {}
        with self.db() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, name TEXT, source TEXT, started REAL, state TEXT, error TEXT DEFAULT '');
            CREATE TABLE IF NOT EXISTS frames(id INTEGER PRIMARY KEY, run TEXT REFERENCES runs ON DELETE CASCADE, ts REAL, off REAL, path TEXT, rec TEXT, seek REAL, motion REAL, box TEXT, kind TEXT, vec BLOB, tag TEXT, enc_ms REAL);
            CREATE INDEX IF NOT EXISTS idx_frames_run ON frames(run,off);
            CREATE TABLE IF NOT EXISTS rules(id INTEGER PRIMARY KEY, name TEXT, prompt TEXT, threshold REAL, seconds REAL, vec BLOB, active INTEGER, needs_review INTEGER, parser TEXT);
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, run TEXT REFERENCES runs ON DELETE CASCADE, rule INTEGER REFERENCES rules, first INTEGER REFERENCES frames, last INTEGER REFERENCES frames, best INTEGER REFERENCES frames, score REAL, hits INTEGER, state TEXT, reason TEXT, local_score REAL, review TEXT, summary TEXT, UNIQUE(run,rule,first));
            """)
            if "counter_prompt" not in {
                row[1] for row in db.execute("PRAGMA table_info(rules)")
            }:
                db.execute(
                    "ALTER TABLE rules ADD COLUMN counter_prompt TEXT NOT NULL DEFAULT ''"
                )
            if "source_name" not in {
                row[1] for row in db.execute("PRAGMA table_info(rules)")
            }:
                db.execute(
                    "ALTER TABLE rules ADD COLUMN source_name TEXT NOT NULL DEFAULT ''"
                )
            if "hold_threshold" not in {
                row[1] for row in db.execute("PRAGMA table_info(rules)")
            }:
                db.execute("ALTER TABLE rules ADD COLUMN hold_threshold REAL")
            if "basic_labels" not in {row[1] for row in db.execute("PRAGMA table_info(frames)")}:
                db.execute("ALTER TABLE frames ADD COLUMN basic_labels TEXT")
            event_notifications.install(db)
            db.execute("UPDATE runs SET state='interrupted' WHERE state='running'")

        self.basics = BasicSemantics(self.textvec)
        with self.db() as db:
            self.basics.backfill(db)

        if new_index or not self._has_rules():
            self.add_rule(
                {
                    "name": "室内人物持续出现",
                    "prompt": CONCEPTS[0]["prompt"],
                    "threshold": CONCEPTS[0]["threshold"],
                    "seconds": 2,
                    "auto_review": True,
                    "parser": "样片演示阈值",
                }
            )
            self.add_rule(
                {
                    "name": "有人手里拿着纸箱",
                    "prompt": CONCEPTS[1]["prompt"],
                    "threshold": CONCEPTS[1]["threshold"],
                    "seconds": 0.5,
                    "auto_review": True,
                    "parser": "样片演示阈值",
                }
            )
        threading.Thread(target=self._review_worker, daemon=True).start()
        with self.db() as db:
            pending = db.execute("""SELECT e.id FROM events e JOIN rules r ON e.rule=r.id
                JOIN frames f ON e.first=f.id JOIN frames l ON e.last=l.id
                WHERE r.needs_review=2 AND e.review IS NULL AND e.hits>=2 AND l.off-f.off>=r.seconds
                ORDER BY e.id DESC LIMIT 16""").fetchall()
        for row in pending:
            self.enqueue_review(row["id"])

    def _has_rules(self):
        with self.db() as db:
            return bool(db.execute("SELECT 1 FROM rules LIMIT 1").fetchone())

    def _review_worker(self):
        while True:
            eid = self.review_queue.get()
            try:
                self.review(eid, "review")
            except Exception as exc:
                with self.db() as db:
                    db.execute(
                        "UPDATE events SET reason=? WHERE id=?",
                        ("自动复核失败：" + str(exc)[:160], eid),
                    )
            finally:
                self.review_queue.task_done()

    def model_call(self, method, *args):
        with self.compute:
            return method(*args)

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.dbfile, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def textvec(self, text):
        with self.lock:
            cached = self.cache.get(text)
        if cached is not None:
            return cached
        v = unit(self.model_call(self.clip.text, text))
        with self.lock:
            if len(self.cache) >= 128:
                self.cache.pop(next(iter(self.cache)))
            self.cache[text] = v
        return v

    def add_rule(self, body):
        name = str(body.get("name", "")).strip()[:100]
        prompt = str(body.get("prompt", name)).strip()[:160]
        if not name or not prompt:
            raise ValueError("填写要匹配的可见画面")
        threshold = clean_number(body.get("threshold", 0.24), -0.5, 0.9, "余弦阈值")
        hold_threshold = (
            clean_number(body["hold_threshold"], -0.5, threshold, "保持阈值")
            if body.get("hold_threshold") is not None
            else threshold
        )
        seconds = clean_number(body.get("seconds", 2), 0, 300, "持续秒数")
        v = self.textvec(prompt)
        with self.rule_lock, self.db() as db:
            rules = db.execute("SELECT count(*) FROM rules WHERE active=1").fetchone()[
                0
            ]
            if rules >= 32:
                raise ValueError("已启用 32 条规则，请先停用一条")
            rid = db.execute(
                "INSERT INTO rules(name,prompt,threshold,seconds,vec,active,needs_review,parser,counter_prompt,source_name,hold_threshold) VALUES(?,?,?,?,?,1,?,?,?,?,?)",
                (
                    name,
                    prompt,
                    threshold,
                    seconds,
                    v.tobytes(),
                    (
                        2
                        if body.get("auto_review")
                        else int(bool(body.get("needs_review", True)))
                    ),
                    str(body.get("parser", "手动")),
                    str(body.get("counter_prompt") or "").strip()[:160],
                    str(body.get("source_name") or "").strip()[:60],
                    hold_threshold,
                ),
            ).lastrowid
        return {"id": rid}

    def start(
        self,
        kind,
        value,
        name="",
        codec="h264",
        source_start=None,
        transport="tcp",
        max_seconds=None,
    ):
        if kind == "preset":
            if not PRESET.is_file():
                raise ValueError("板端尚未配置摄像头")
            preset = json.loads(PRESET.read_text())
            kind, value, name, codec, transport = (
                "rtsp",
                preset["main_url"],
                "办公室",
                "h264",
                "udp",
            )
        if transport not in ("tcp", "udp"):
            raise ValueError("RTSP 传输方式无效")
        if max_seconds is not None:
            max_seconds = clean_number(max_seconds, 1, 86400, "采集时长")
        if codec not in {"h264", "hevc"}:
            raise ValueError("选择 H.264 或 H.265")
        if kind == "sample":
            if value not in SAMPLES:
                raise ValueError("未知样片")
            name, filename = SAMPLES[value]
            source = ROOT / "samples" / filename
        elif kind == "upload":
            source = Path(value)
        elif kind == "rtsp":
            from urllib.parse import urlsplit

            addr = urlsplit(value)
            if addr.scheme not in ("rtsp", "rtsps") or not addr.hostname:
                raise ValueError("需要完整的 RTSP 地址")
            source = value
        else:
            raise ValueError("未知来源")
        if kind != "rtsp" and not source.is_file():
            raise ValueError("录像不存在")
        if source_start is not None:
            source_start = clean_number(source_start, 0, 4102444800, "录像开始时间")
        with self.lock:
            if self.job["status"] == "running":
                raise ValueError("单路评估正在运行，请等当前任务完成或先停止")
            sid = uuid.uuid4().hex
            name = str(name or "摄像头 01")[:60]
            with self.db() as db:
                db.execute(
                    "INSERT INTO runs(id,name,source,started,state) VALUES(?,?,?,?,?)",
                    (sid, name, kind, time.time(), "running"),
                )
            self.job = {
                "id": sid,
                "name": name,
                "status": "running",
                "count": 0,
                "started": time.time(),
            }
            self.stop = threading.Event()
            threading.Thread(
                target=self._ingest,
                args=(sid, source, kind, codec, source_start, transport, max_seconds),
                daemon=True,
            ).start()
            return dict(self.job)

    def _prune(self, now):
        with self.db() as db:
            old = db.execute(
                "SELECT id FROM runs WHERE state!='running' AND started<?",
                (now - 7 * 86400,),
            ).fetchall()
            db.executemany("DELETE FROM runs WHERE id=?", old)
        for row in old:
            shutil.rmtree(self.media / row[0], ignore_errors=True)

    def _ingest(self, sid, source, kind, codec, source_start, transport, max_seconds):
        active = {}
        state, error = "done", ""
        try:
            self._prune(time.time())
            base = self.media / sid
            opts = {
                "rtsp_transport": transport,
                "max_seconds": max_seconds,
                "camera_id": "cam1",
                "stop_event": self.stop,
                "decoder": codec + "_taco" if self.board else codec,
            }
            if source_start is not None:
                opts["source_start"] = source_start
            if os.getenv("DEMO_FFMPEG"):
                opts["ffmpeg"] = os.environ["DEMO_FFMPEG"]
            frames = iter_frames(str(source), base, **opts)
            if kind == "rtsp" and self.buffer_live:

                def depth(n):
                    with self.lock:
                        self.job["index_backlog"] = n
                        self.job["peak_index_backlog"] = max(
                            n, self.job.get("peak_index_backlog", 0)
                        )

                # The queue holds metadata; the JPEG and stream-copy clip are already on disk.
                frames = buffered_live_frames(frames, self.stop, depth)
            try:
                for item in frames:
                    t0 = time.monotonic()
                    v = unit(self.model_call(self.clip.image, str(item["path"])))
                    enc_ms = 1000 * (time.monotonic() - t0)
                    basic_scores, matches = self.basics.classify(v)
                    tag, basic_labels = self.basics.fields(matches)

                    def rel(p):
                        return str(Path(p).resolve().relative_to(self.media))

                    with self.db() as db:
                        fid = db.execute(
                            "INSERT INTO frames(run,ts,off,path,rec,seek,motion,box,kind,vec,tag,enc_ms,basic_labels) "
                            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (
                                sid,
                                item["timestamp"],
                                item["offset"],
                                rel(item["path"]),
                                rel(item["recording"]),
                                item["recording_offset"],
                                item["motion"],
                                json.dumps(item.get("motion_box")),
                                item["kind"],
                                v.tobytes(),
                                tag,
                                enc_ms,
                                basic_labels,
                            ),
                        ).lastrowid
                    self._gate(active, sid, fid, item["offset"], v, basic_scores)
                    with self.lock:
                        self.job["count"] += 1
                        self.job["capture_drops"] = item.get("capture_drops", 0)
                    if item["offset"] > 0 and self.job["count"] % 60 == 0:
                        self._prune(time.time())
                        if kind == "rtsp":
                            self._prune_live(sid, item["offset"] - 3600)
            finally:
                frames.close()
            if self.stop.is_set():
                state = "stopped"
        except Exception as exc:
            state, error = "failed", str(exc)
            if kind == "rtsp":
                error = error.replace(str(source), "[RTSP]")
        finally:
            try:
                for group in list(active.values()):
                    self._finish(sid, group)
            except Exception as exc:
                state, error = "failed", str(exc)
            with self.db() as db:
                db.execute(
                    "UPDATE runs SET state=?,error=? WHERE id=?",
                    (state, error[:500], sid),
                )
            if kind == "upload":
                Path(source).unlink(missing_ok=True)
            with self.lock:
                self.job.update(status=state, error=error[:500], ended=time.time())

    def _prune_live(self, sid, offset):
        if offset <= 0:
            return
        trash = []
        with self.db() as db:
            old = db.execute(
                "SELECT rec FROM frames WHERE run=? GROUP BY rec HAVING max(off)<?",
                (sid, offset),
            ).fetchall()
            for (rec,) in old:
                db.execute(
                    "DELETE FROM events WHERE run=? AND first IN (SELECT id FROM frames WHERE rec=?)",
                    (sid, rec),
                )
                if db.execute(
                    "SELECT 1 FROM events WHERE last IN (SELECT id FROM frames WHERE rec=?) OR best IN (SELECT id FROM frames WHERE rec=?) LIMIT 1",
                    (rec, rec),
                ).fetchone():
                    continue
                trash.extend(
                    self.media / row[0]
                    for row in db.execute("SELECT path FROM frames WHERE rec=?", (rec,))
                )
                db.execute("DELETE FROM frames WHERE rec=?", (rec,))
            remaining = [
                self.media / row[0]
                for row in db.execute(
                    "SELECT DISTINCT rec FROM frames WHERE run=?", (sid,)
                )
            ]
        for path in trash:
            path.unlink(missing_ok=True)
        prune_unindexed_segments(self.media / sid, offset, remaining)

    @property
    def board(self):
        return self.clip.backend == "ea6530-npu"

    def _gate(self, active, sid, fid, off, vec, basic_scores):
        with self.db() as db:
            rules = db.execute(
                "SELECT * FROM rules WHERE active=1 AND (source_name='' OR source_name=(SELECT name FROM runs WHERE id=?))",
                (sid,),
            ).fetchall()
        enabled = {r["id"] for r in rules}
        for disabled in set(active) - enabled:
            self._finish(sid, active.pop(disabled))
        for r in rules:
            key = r["id"]
            score = basic_scores.get(r["prompt"])
            if score is None:
                score = float(vec @ np.frombuffer(r["vec"], dtype="<f4"))
            group = active.get(key)
            if group and (
                off - group["end"] > 1.8
                or score
                < (
                    r["hold_threshold"]
                    if r["hold_threshold"] is not None
                    else r["threshold"]
                )
                or off - group["start"] >= max(30, r["seconds"] + 2)
            ):
                self._finish(sid, active.pop(key))
                group = None
            if group is None and score < r["threshold"]:
                continue
            if group is None:
                group = active[key] = {
                    "r": dict(r),
                    "start": off,
                    "end": off,
                    "first": fid,
                    "last": fid,
                    "best": fid,
                    "score": score,
                    "hits": 0,
                    "strong_hits": 0,
                }
            group.update(end=off, last=fid, hits=group["hits"] + 1)
            group["strong_hits"] += int(score >= r["threshold"])
            if score > group["score"]:
                group.update(best=fid, score=score)
            # Publish while the condition is present. Finalization refreshes the full evidence span.
            if (
                group["strong_hits"] >= 2
                and off - group["start"] >= r["seconds"]
                and "published" not in group
            ):
                self._finish(sid, group, final=False)
                group["published"] = True

    def _finish(self, sid, g, *, final=True):
        r = g["r"]
        enough = g["strong_hits"] >= 2 and g["end"] - g["start"] >= r["seconds"]
        state = "pending" if r["needs_review"] or not enough else "confirmed"
        reason = (
            (
                "已满足时序规则，等待视觉复核"
                if r["needs_review"]
                else "多帧连续达到语义与持续时间阈值"
            )
            if enough
            else "命中持续时间或独立采样帧数不足"
        )
        if state == "confirmed" and RELATION.search(r["prompt"]):
            state = "pending"
            reason = "动作过程或人和物体的关系需要核对录像"
        with self.db() as db:
            db.execute(
                """INSERT INTO events(run,rule,first,last,best,score,hits,state,reason) VALUES(?,?,?,?,?,?,?,?,?)
                ON CONFLICT(run,rule,first) DO UPDATE SET last=excluded.last,best=excluded.best,score=excluded.score,hits=excluded.hits,
                state=CASE WHEN events.review IS NULL OR events.last!=excluded.last THEN excluded.state ELSE events.state END,
                reason=CASE WHEN events.review IS NULL OR events.last!=excluded.last THEN excluded.reason ELSE events.reason END,
                review=CASE WHEN events.last=excluded.last THEN events.review END,
                summary=CASE WHEN events.last=excluded.last THEN events.summary END,
                local_score=CASE WHEN events.last=excluded.last THEN events.local_score END""",
                (
                    sid,
                    r["id"],
                    g["first"],
                    g["last"],
                    g["best"],
                    g["score"],
                    g["hits"],
                    state,
                    reason,
                ),
            )

        if final and enough and r["needs_review"] == 2:
            with self.db() as db:
                row = db.execute(
                    "SELECT id,review FROM events WHERE run=? AND rule=? AND first=?",
                    (sid, r["id"], g["first"]),
                ).fetchone()
            if row and not row["review"]:
                self.enqueue_review(row["id"])

    def enqueue_review(self, eid):
        try:
            self.review_queue.put_nowait(eid)
        except queue.Full:
            with self.db() as db:
                db.execute(
                    "UPDATE events SET reason=? WHERE id=?",
                    ("复核队列已满，可手动复核", eid),
                )

    def frame(self, row):
        return {
            "id": row["id"],
            "run": row["run"],
            "name": row["name"],
            "ts": row["ts"],
            "off": row["off"],
            "image": "/media/" + row["path"],
            "video": "/media/" + row["rec"],
            "seek": row["seek"],
            "tag": row["tag"],
            "basic_labels": json.loads(row["basic_labels"]) if row["basic_labels"] is not None else None,
            "motion": row["motion"],
            "kind": row["kind"],
        }

    def attributes(self, text):
        # Apply only attributes actually present in the request. Limit auxiliary encodes.
        terms = re.findall(
            r"(?:黑|白|红|蓝|黄|绿|橙|灰)色(?:的)?(?:上衣|外套|衣服|夹克|裤子|背包)|纸箱|背包|眼镜|帽子|椅子",
            text,
        )
        return list(dict.fromkeys(term for term in terms if term != text))[:3]

    def search(
        self, text="", image=None, run="", period="", event_state="", parse=False
    ):
        start = time.monotonic()
        intent = None
        if image is None:
            text = str(text).strip()
            if not text or len(text) > 300:
                raise ValueError("填写 1 至 300 字的查询")
            if parse:
                instruction = text
                intent = self.model_call(self.language.intent, text)
                if intent.get("task") == "alert":
                    return {"intent": intent, "proposal": True}
                text = intent.get("semantic") or text
                period = period or intent.get("period", "")
                if not run:
                    with self.db() as db:
                        names = db.execute("SELECT DISTINCT name FROM runs").fetchall()
                    location = intent.get("location") or ""
                    match = next(
                        (
                            r[0]
                            for r in names
                            if r[0] in str(location) or r[0] in instruction
                        ),
                        None,
                    )
                    if match:
                        run = "name:" + match
                        text = text.replace(match, "").strip(" 的，。") or text
            vector = self.textvec(text)
        else:
            vector = unit(self.model_call(self.clip.image, str(image)))
        attrs = self.attributes(text) if image is None else []
        features = np.stack([self.textvec(x) for x in attrs]) if attrs else None
        enc_ms = 1000 * (time.monotonic() - start)
        conditions, params = [], []
        if run:
            by_name = run.startswith("name:")
            conditions.append("r.name=?" if by_name else "f.run=?")
            params.append(run[5:] if by_name else run)
        bounds = clock_range(period)
        if bounds:
            conditions.append("f.ts>=? AND f.ts<?")
            params.extend(bounds)
        if event_state in {"confirmed", "pending", "filtered"}:
            conditions.append(
                "EXISTS(SELECT 1 FROM events e WHERE e.run=f.run AND f.id BETWEEN e.first AND e.last AND e.state=?)"
            )
            params.append(event_state)
        sql = "SELECT f.*,r.name FROM frames f JOIN runs r ON r.id=f.run" + (
            " WHERE " + " AND ".join(conditions) if conditions else ""
        )
        with self.db() as db:
            scored = []
            cursor = db.execute(sql, params)
            while True:
                rows = cursor.fetchmany(256)
                if not rows:
                    break
                values = (
                    np.stack([np.frombuffer(row["vec"], dtype="<f4") for row in rows])
                    @ vector
                )
                scored.extend(
                    (float(score), self.frame(row)) for row, score in zip(rows, values)
                )
            ranked = sorted(scored, key=lambda x: -x[0])
            if attrs and ranked:
                pool = ranked[:96]
                ids = [item["id"] for _, item in pool]
                subset = {
                    r["id"]: np.frombuffer(r["vec"], dtype="<f4")
                    for r in db.execute(
                        "SELECT id,vec FROM frames WHERE id IN ("
                        + ",".join("?" * len(ids))
                        + ")",
                        ids,
                    )
                }

                def refined(pair):
                    cosine, item = pair
                    attribute = float(np.mean(features @ subset[item["id"]]))
                    item["attribute_score"] = attribute
                    item["rank_score"] = 0.8 * cosine + 0.2 * attribute
                    return item["rank_score"]

                ranked = sorted(pool, key=refined, reverse=True) + ranked[len(pool) :]
        hits = []
        for score, item in ranked:
            if any(
                x["run"] == item["run"] and abs(x["off"] - item["off"]) < 2.0
                for x in hits
            ):
                continue
            hits.append(dict(item, score=min(1, score)))
            if len(hits) >= 12:
                break
        return {
            "query": text,
            "intent": intent,
            "attributes": attrs,
            "hits": hits,
            "candidates": len(scored),
            "encode_ms": round(enc_ms, 1),
            "ms": round(1000 * (time.monotonic() - start), 1),
        }

    def detail(self, eid):
        with self.db() as db:
            e = db.execute(
                """SELECT e.*,r.name AS rule_name,r.prompt,r.seconds,r.threshold,r.needs_review,r.counter_prompt,COALESCE(r.hold_threshold,r.threshold) AS hold_threshold FROM events e JOIN rules r ON r.id=e.rule WHERE e.id=?""",
                (eid,),
            ).fetchone()
            if not e:
                raise ValueError("事件不存在")
            frames = db.execute(
                "SELECT f.*,r.name FROM frames f JOIN runs r ON r.id=f.run WHERE run=? AND f.id IN (?,?,?) ORDER BY off",
                (e["run"], e["first"], e["best"], e["last"]),
            ).fetchall()
            first, last = frames[0], frames[-1]
            ctx = db.execute(
                "SELECT f.*,r.name FROM frames f JOIN runs r ON r.id=f.run WHERE run=? AND off BETWEEN ? AND ? ORDER BY off",
                (e["run"], first["off"] - 2, last["off"] + 2),
            ).fetchall()
            window = [row for row in ctx if first["off"] <= row["off"] <= last["off"]]
            timing = {
                "before": [row["id"] for row in ctx if row["off"] < first["off"]],
                "after": [row["id"] for row in ctx if row["off"] > last["off"]],
                "periodic_frames": sum(row["kind"] == "periodic" for row in window),
                "motion_frames": sum(row["kind"] == "motion" for row in window),
                "max_gap_s": round(max((b["off"] - a["off"] for a, b in zip(window, window[1:])), default=0), 3),
            }
            recordings = {}
            for row in ctx:
                recordings.setdefault(
                    row["rec"],
                    {"url": "/media/" + row["rec"], "start": row["off"] - row["seek"]},
                )
        obj = dict(e)
        obj.update(
            frames=[self.frame(r) for r in frames],
            context=[self.frame(r) for r in ctx],
            recordings=list(recordings.values()),
            temporal_evidence=timing,
            start=first["off"],
            end=last["off"],
            name=first["name"],
        )
        for key in ("review", "summary"):
            if obj[key]:
                obj[key] = json.loads(obj[key])
        if obj["summary"] and obj["summary"].get("summary_version") != SUMMARY_VERSION:
            obj["summary"] = None
        return obj

    def review(self, eid, action):
        with self.review_lock:
            d = self.detail(eid)
            evidence = {
                k: d[k]
                for k in (
                    "rule_name",
                    "prompt",
                    "seconds",
                    "threshold",
                    "start",
                    "end",
                    "score",
                    "hits",
                    "state",
                    "reason",
                    "name",
                )
            }
            evidence.update(
                semantic=d["prompt"],
                status=d["state"],
                rule=d["prompt"],
                duration=round(d["end"] - d["start"], 2),
                camera=d["name"],
            )
            if action == "describe":
                previous = d.get("summary")
                if previous and previous.get("executed"):
                    d["summary"] = dict(
                        previous,
                        executed=False,
                        cache_hit=True,
                        mode="event_cache",
                        origin_mode=previous["mode"],
                        origin_total_ms=previous.get("total_ms"),
                        total_ms=0,
                        load_ms=0,
                        inference_ms=0,
                    )
                    return d
                result = self.model_call(self.language.describe, evidence)
                with self.db() as db:
                    db.execute(
                        "UPDATE events SET summary=? WHERE id=? AND last=? AND state=?",
                        (
                            json.dumps(result, ensure_ascii=False),
                            eid,
                            d["last"],
                            d["state"],
                        ),
                    )
                return self.detail(eid)
            from clip_runtime.temporal_evidence import classify
            from tempfile import NamedTemporaryFile

            with self.db() as db:
                indexed = db.execute(
                    "SELECT id,path,box,off,motion,vec FROM frames WHERE run=? AND id BETWEEN ? AND ? ORDER BY off,id",
                    (d["run"], d["first"], d["last"]),
                ).fetchall()
            pos = self.textvec(d["prompt"])
            counter = self.textvec(d["counter_prompt"]) if d.get("counter_prompt") else None

            def scores(vector):
                return {"cosine": float(pos @ vector),
                        "counter_cosine": float(counter @ vector) if counter is not None else None}

            series = [{"frame_id": frame["id"], "offset": frame["off"],
                       **scores(np.frombuffer(frame["vec"], dtype="<f4"))} for frame in indexed]
            key_ids = {d["first"], d["best"], d["last"]}
            if series and len(key_ids) < 3:
                key_ids.add(series[len(series) // 2]["frame_id"])
            observations = [frame for frame in series if frame["frame_id"] in key_ids]

            roi, local_score = None, None
            # Reject tiny boxes and scene cuts. Select only one useful motion region.
            for frame in sorted(indexed, key=lambda f: -f["motion"]):
                if not frame["motion"]:
                    break
                box = json.loads(frame["box"]) if frame["box"] else None
                if not box or len(box) != 4:
                    continue
                x1, y1, x2, y2 = box
                if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1
                        and 0.02 <= (x2-x1)*(y2-y1) <= 0.85):
                    continue
                with Image.open(self.media / frame["path"]) as image:
                    w, h = image.size
                    rect = tuple(round(v*side) for v, side in zip(box, (w, h, w, h)))
                    if rect[2]-rect[0] <= 15 or rect[3]-rect[1] <= 15:
                        continue
                    with NamedTemporaryFile(suffix=".jpg", dir=self.data) as crop:
                        image.crop(rect).convert("RGB").save(crop, format="JPEG")
                        crop.flush()
                        vector = unit(self.model_call(self.clip.image, crop.name))
                roi = {"frame_id": frame["id"], "offset": frame["off"], "box": box, **scores(vector)}
                local_score = roi["cosine"]
                break
            hold = d["hold_threshold"] if d.get("hold_threshold") is not None else d["threshold"]
            decision = classify(series, observations, roi, threshold=d["threshold"], hold=hold,
                                seconds=d["seconds"], prompt=d["prompt"])
            state, reason = decision["state"], decision["reason"]
            result = {
                **decision, "review_version": 2, "model": "CNCLIP FP16", "mode": self.clip.backend,
                "executed": True, "method": "temporal_full_frame_and_paired_motion_roi",
                "frames": observations, "frames_reviewed": len(observations),
                "counter_prompt": d.get("counter_prompt") or "", "roi": roi,
                "description": reason + " · " + " · ".join(
                    f"{frame['offset']:.1f}s 余弦 {frame['cosine']:.3f}" for frame in observations
                ),
            }
            with self.db() as db:
                db.execute(
                    "UPDATE events SET state=?,reason=?,local_score=?,review=?,summary=CASE WHEN state=? THEN summary END WHERE id=? AND last=? AND best=?",
                    (
                        state,
                        reason,
                        local_score,
                        json.dumps(result, ensure_ascii=False),
                        state,
                        eid,
                        d["last"],
                        d["best"],
                    ),
                )
            return self.detail(eid)

    def status(self):
        with self.db() as db:
            runs = [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM runs ORDER BY started DESC LIMIT 200"
                )
            ]
            rules = [
                dict(r)
                for r in db.execute(
                    "SELECT id,name,prompt,threshold,seconds,active,needs_review,parser,counter_prompt,source_name,COALESCE(hold_threshold,threshold) AS hold_threshold FROM rules ORDER BY id DESC"
                )
            ]
            events = [
                dict(r)
                for r in db.execute(
                    """SELECT e.id,e.state,e.reason,e.score,e.hits,r.name AS rule_name,s.name,f.path,f.off,f.ts,e.run FROM events e JOIN rules r ON e.rule=r.id JOIN frames f ON e.best=f.id JOIN runs s ON e.run=s.id ORDER BY f.ts DESC,e.id DESC LIMIT 80"""
                )
            ]
            recent = [
                self.frame(r)
                for r in db.execute(
                    "SELECT f.*,r.name FROM frames f JOIN runs r ON r.id=f.run ORDER BY f.id DESC LIMIT 90"
                )
            ]
            preview_frames = []
            preview_sources = set()
            for run in runs:
                if run["name"] in preview_sources:
                    continue
                picks = db.execute(
                    "SELECT f.*,? AS name FROM frames f WHERE run=? ORDER BY id DESC LIMIT 16",
                    (run["name"], run["id"]),
                ).fetchall()
                if picks:
                    preview_sources.add(run["name"])
                    preview_frames.extend(self.frame(row) for row in picks)
                if len(preview_sources) >= 8:
                    break
            total = db.execute("SELECT count(*) FROM frames").fetchone()[0]
            count = db.execute("SELECT count(*) FROM events").fetchone()[0]
            notices = event_notifications.recent(db)
        with self.lock:
            job = dict(self.job)
        return {
            "backend": self.clip.backend,
            "basic_semantics": {"metric": "cosine", "threshold_source": "样片演示阈值",
                                "concepts": CONCEPTS},
            "has_camera_preset": PRESET.is_file(),
            "live_queue_limit": 256 if self.buffer_live else 0,
            "language": self.language.status(),
            "runs": runs,
            "rules": rules,
            "events": events,
            "frames": recent,
            "preview_frames": preview_frames,
            "total": total,
            "event_count": count,
            "notifications": notices,
            "job": job,
        }
