"""SQLite outbox for recoverable indexing work; memory queues only wake workers."""
import time


class IndexJobs:
    def __init__(self, db_factory, clock=time.time):
        self.db = db_factory
        self.clock = clock
        with self.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS structured_jobs (
                    event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
                    stage INTEGER NOT NULL CHECK(stage IN (1,2)),
                    queued_at REAL NOT NULL, next_at REAL NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY(event_id,stage));
                CREATE INDEX IF NOT EXISTS structured_jobs_due ON structured_jobs(stage,next_at,queued_at);
            """)

    def enqueue(self, event_id, stage):
        now = self.clock()
        with self.db() as db:
            db.execute("INSERT OR IGNORE INTO structured_jobs(event_id,stage,queued_at,next_at) VALUES(?,?,?,?)",
                       (int(event_id), int(stage), now, now))

    def reconcile(self):
        """Repair a crash between event publication and enqueue, or index publication and ack."""
        now = self.clock()
        with self.db() as db:
            db.execute("""DELETE FROM structured_jobs WHERE NOT EXISTS
                          (SELECT 1 FROM events e WHERE e.id=event_id)""")
            db.execute("""DELETE FROM structured_jobs WHERE
                (stage=1 AND EXISTS(SELECT 1 FROM event_structured s WHERE s.event_id=structured_jobs.event_id))
                OR (stage=2 AND EXISTS(SELECT 1 FROM event_structured s WHERE s.event_id=structured_jobs.event_id AND s.stage>=2))""")
            db.execute("""INSERT OR IGNORE INTO structured_jobs(event_id,stage,queued_at,next_at)
                SELECT e.id,1,?,? FROM events e LEFT JOIN event_structured s ON s.event_id=e.id
                WHERE s.event_id IS NULL AND e.source_kind!='sample'""", (now, now))
            db.execute("""INSERT OR IGNORE INTO structured_jobs(event_id,stage,queued_at,next_at)
                SELECT s.event_id,2,?,? FROM event_structured s JOIN events e ON e.id=s.event_id
                WHERE s.stage=1 AND e.source_kind!='sample'""", (now, now))

    def claim(self, stage):
        now = self.clock()
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT event_id FROM structured_jobs WHERE stage=? AND next_at<=?
                ORDER BY queued_at,event_id LIMIT 1""", (stage, now)).fetchone()
            if row is None:
                return None
            event_id = int(row[0])
            # A crashed worker's lease expires; no pending job is lost on restart.
            db.execute("UPDATE structured_jobs SET attempts=attempts+1,next_at=? WHERE event_id=? AND stage=?",
                       (now + 60, event_id, stage))
            return event_id

    def finish(self, event_id, stage, success, error=""):
        with self.db() as db:
            if success:
                db.execute("DELETE FROM structured_jobs WHERE event_id=? AND stage=?", (event_id, stage))
                return
            row = db.execute("SELECT attempts FROM structured_jobs WHERE event_id=? AND stage=?", (event_id, stage)).fetchone()
            if row is not None:
                delay = min(60, 3 * 2 ** min(max(int(row[0])-1, 0), 5))
                db.execute("UPDATE structured_jobs SET next_at=?,last_error=? WHERE event_id=? AND stage=?",
                           (self.clock()+delay, str(error or "资源暂忙，等待重试")[:160], event_id, stage))

    def status(self):
        now = self.clock()
        with self.db() as db:
            rows = db.execute("SELECT stage,count(*),min(queued_at),sum(attempts>1) FROM structured_jobs GROUP BY stage").fetchall()
        result = {"stage1_pending": 0, "stage2_pending": 0, "oldest_wait_seconds": 0, "retry_jobs": 0}
        for stage, count, oldest, retries in rows:
            result[f"stage{stage}_pending"] = count
            result["oldest_wait_seconds"] = max(result["oldest_wait_seconds"], max(0, round(now-oldest, 1)))
            result["retry_jobs"] += retries or 0
        return result
