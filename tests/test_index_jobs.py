from contextlib import contextmanager
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from structured_engine.job_queue import IndexJobs


class DurableIndexTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'queue.sqlite3'
        self.now = 100.0
        with self.db() as db:
            db.executescript("CREATE TABLE events(id INTEGER PRIMARY KEY,source_kind TEXT DEFAULT 'rtsp');"
                             "CREATE TABLE event_structured(event_id INTEGER PRIMARY KEY,stage INTEGER);")
            db.executemany('INSERT INTO events(id) VALUES(?)',[(i,) for i in range(1,401)])
        self.jobs = IndexJobs(self.db, clock=lambda:self.now)

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path)
        try:
            with db:
                yield db
        finally:
            db.close()

    def test_reconcile_recovers_more_than_the_old_256_memory_slots_and_survives_restart(self):
        self.jobs.reconcile()
        self.assertEqual(self.jobs.status()['stage1_pending'],400)
        reopened = IndexJobs(self.db, clock=lambda:self.now)
        self.assertEqual(reopened.claim(1),1)
        self.assertEqual(reopened.claim(1),2)
        self.assertEqual(reopened.status()['stage1_pending'],400)

    def test_failed_work_retries_without_starving_older_or_newer_events(self):
        self.jobs.enqueue(1,1);self.jobs.enqueue(2,1)
        self.assertEqual(self.jobs.claim(1),1)
        self.jobs.finish(1,1,False,'temporarily busy')
        self.assertEqual(self.jobs.claim(1),2)
        self.jobs.finish(2,1,True)
        self.assertIsNone(self.jobs.claim(1))
        self.now += 4
        self.assertEqual(self.jobs.claim(1),1)
        self.assertEqual(self.jobs.status()['retry_jobs'],1)
        self.jobs.finish(1,1,True)
        self.assertEqual(self.jobs.status()['stage1_pending'],0)

    def test_crash_between_commit_and_ack_does_not_reindex_a_completed_event(self):
        self.jobs.reconcile()
        self.jobs.claim(1)
        with self.db() as db:
            db.execute('INSERT INTO event_structured VALUES(1,1)')
        self.jobs.reconcile()
        self.assertEqual(self.jobs.status()['stage1_pending'],399)
        self.assertEqual(self.jobs.status()['stage2_pending'],1)
        self.assertEqual(self.jobs.claim(2),1)
        with self.db() as db:
            db.execute('UPDATE event_structured SET stage=2 WHERE event_id=1')
        self.jobs.reconcile()
        self.assertEqual(self.jobs.status()['stage2_pending'],0)

    def test_abandoned_lease_expires_and_duplicate_enqueues_do_not_reset_age(self):
        self.jobs.enqueue(1,1);self.jobs.enqueue(1,1)
        self.jobs.claim(1)
        self.now += 61
        self.assertEqual(self.jobs.claim(1),1)
        self.assertEqual(self.jobs.status()['oldest_wait_seconds'],61)


if __name__=='__main__':
    unittest.main()
