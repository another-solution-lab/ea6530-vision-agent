"""A bounded device-local audit of analysis, persistence and operator requests."""

from contextlib import closing
import json
import re
import sqlite3
import threading
import time


class ActivityLog:
    def __init__(self, directory):
        self.lock = threading.Lock()
        self.path = str(directory / "activity.sqlite3")
        self.writer = sqlite3.connect(self.path, check_same_thread=False)
        self.writer.execute("PRAGMA journal_mode=WAL")
        self.writer.execute("PRAGMA synchronous=NORMAL")
        self.writer.execute(
            "CREATE TABLE IF NOT EXISTS activity(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, kind TEXT NOT NULL, camera TEXT NOT NULL, message TEXT NOT NULL, detail TEXT NOT NULL)"
        )
        self.writer.commit()

    def record(self, kind, camera, message, **detail):
        payload = re.sub(
            r'rtsps?://[^\s"\\]+',
            "[视频源]",
            json.dumps(detail, ensure_ascii=False, default=str),
            flags=re.I,
        )
        with self.lock, self.writer:
            row = self.writer.execute(
                "INSERT INTO activity(ts,kind,camera,message,detail) VALUES(?,?,?,?,?)",
                (time.time(), kind, camera or "", message, payload),
            ).lastrowid
            if row % 256 == 0:
                self.writer.execute("DELETE FROM activity WHERE id<=?", (row - 20000,))

    def recent(self, kind="", camera_id="", limit=100, before=0, after=None):
        conditions, values = [], []
        for column, value in (("kind", kind), ("camera", camera_id)):
            if value:
                conditions.append(column + " = ?")
                values.append(value)
        if before:
            conditions.append("id < ?")
            values.append(int(before))
        if after is not None:
            conditions.append("id > ?")
            values.append(int(after))
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        order = "ASC" if after is not None else "DESC"
        values.append(min(250, max(1, int(limit))))
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                f"SELECT * FROM activity{where} ORDER BY id {order} LIMIT ?", values
            )
            return [
                dict(id=i, ts=t, kind=k, camera_id=c, message=m, detail=json.loads(d))
                for i, t, k, c, m, d in rows
            ]
