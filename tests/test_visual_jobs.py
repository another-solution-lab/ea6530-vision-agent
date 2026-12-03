"""Raw alert/queue migration and retained text Agent resource ownership."""

import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_event_storage import MP4, sample

from event_store import EventStore
from visual_jobs import AgentRuntime, ForegroundCompute

LEGACY_TRIGGER = """CREATE TRIGGER visual_on_new_alert AFTER INSERT ON event_alerts BEGIN
    INSERT INTO visual_jobs VALUES('alert-'||NEW.id,'alert',NEW.id);
    INSERT INTO visual_items VALUES('alert-'||NEW.id,'queued',NULL,NULL);
END"""


class RawAlertStorage(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data = Path(self.temp.name)

    def test_fresh_install_saves_events_media_and_late_alerts_without_any_visual_queue(
        self,
    ):
        store = EventStore(self.data, None)
        initial = store.save_event("cam", sample(10), MP4)
        event = sample(20)
        event["alerts"] = []
        late = store.save_event("cam", event, MP4)
        store.attach_alert("cam", dict(type="parcel", time=20.0, motion_start=20.0))
        self.assertEqual({i["event_id"] for i in store.list_alerts()}, {initial, late})
        for a in store.alert_history()["items"]:
            self.assertNotIn("review", a)
        with store.db() as db:
            self.assertFalse(
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name LIKE 'visual_%'"
                ).fetchone()
            )
        self.assertTrue(store.detail(late)["has_alert"])
        self.assertFalse((self.data / "visual-attributes.sqlite3").exists())
        self.assertFalse((self.data / ".visual-inputs").exists())

    def test_upgrade_preserves_originals_and_historical_judgments_without_replaying_any_jobs(
        self,
    ):
        store = EventStore(self.data, None)
        first = store.save_event("cam", sample(1), MP4)
        before = store.detail(first)
        with store.db() as db:
            db.executescript("""
                CREATE TABLE visual_jobs(id TEXT PRIMARY KEY,kind TEXT,alert_id INTEGER);
                CREATE TABLE visual_items(job TEXT,state TEXT,reason TEXT,evidence TEXT);
                CREATE TABLE visual_refs(job TEXT,image BLOB);
                INSERT INTO visual_jobs VALUES('old','search_image',NULL);
                INSERT INTO visual_items VALUES('old','completed','prior reason','{"answer":"旧证据"}');
                INSERT INTO visual_items VALUES('old','running','in flight',NULL);
                INSERT INTO visual_items VALUES('old','queued','waiting',NULL);
                INSERT INTO visual_refs VALUES('old',X'1234');
            """)
            db.execute(LEGACY_TRIGGER)
        legacy_raw = store.save_event("cam", sample(2), MP4)
        with store.db() as db:
            original_alerts = list(
                map(tuple, db.execute("SELECT * FROM event_alerts ORDER BY id"))
            )
            job_count = db.execute("SELECT count(*) FROM visual_jobs").fetchone()[0]
        upgraded = EventStore(self.data, None)
        with upgraded.db() as db:
            self.assertEqual(
                original_alerts,
                list(map(tuple, db.execute("SELECT * FROM event_alerts ORDER BY id"))),
            )
            self.assertFalse(
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='visual_on_new_alert'"
                ).fetchone()
            )
            self.assertEqual(
                db.execute("SELECT image FROM visual_refs").fetchone()[0], b"\x12\x34"
            )
            self.assertEqual(
                [
                    tuple(r)
                    for r in db.execute(
                        "SELECT state,reason,evidence FROM visual_items WHERE job='old' ORDER BY rowid"
                    )
                ],
                [
                    ("completed", "prior reason", '{"answer":"旧证据"}'),
                    ("cancelled", "in flight", None),
                    ("cancelled", "waiting", None),
                ],
            )
        self.assertEqual(upgraded.detail(first), before)
        self.assertEqual(
            upgraded.media_file(*before["video"].split("/")[-2:]).read_bytes(), MP4
        )
        self.assertEqual(len(upgraded.detail(legacy_raw)["alerts"]), 1)
        upgraded.save_event("cam", sample(3), MP4)
        restarted = EventStore(self.data, None)
        with restarted.db() as db:
            self.assertEqual(
                db.execute("SELECT count(*) FROM visual_jobs").fetchone()[0], job_count
            )
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM visual_items WHERE state IN('running','queued')"
                ).fetchone()[0],
                0,
            )
            # Rollback can reinstall the old trigger and create only future work.
            db.execute(LEGACY_TRIGGER)
        restarted.save_event("cam", sample(4), MP4)
        with restarted.db() as db:
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM visual_items WHERE state='queued'"
                ).fetchone()[0],
                1,
            )


class TextEngine:
    def __init__(self):
        self.calls = []
        self.is_loaded = False

    def text(self, prompt, *, cancelled):
        if cancelled():
            raise InterruptedError
        self.is_loaded = True
        self.calls.append(prompt)
        return dict(native_pid=12, load_ms=17, elapsed_ms=21)

    def close(self):
        self.is_loaded = False

    @contextmanager
    def resident_image(self):
        yield self.is_loaded


class TaskAgentAdmission(unittest.TestCase):
    def test_new_analysis_waits_for_queued_customer_without_deadlocking_owner(self):
        compute=ForegroundCompute();order=[];queued=threading.Event()
        def query():
            queued.set()
            with compute:order.append('query')
        def analysis():
            with compute.camera():order.append('analysis')
        with ThreadPoolExecutor(max_workers=2) as pool:
            with compute.camera():
                customer=pool.submit(query);queued.wait(1)
                deadline=time.monotonic()+1
                while not compute.demanded('coexist') and time.monotonic()<deadline:time.sleep(.001)
                with compute.camera():pass  # Reentrant owner cannot wait behind its own waiter.
                background=pool.submit(analysis)
                self.assertFalse(background.done())
            customer.result(1);background.result(1)
        self.assertEqual(order,['query','analysis'])

    def test_boot_preparation_loads_once_before_continuous_capture(self):
        runtime = self.runtime(keep_warm=True)
        with self.compute.camera():
            runtime.prepare_before_capture()
        runtime.prepare_before_capture()
        self.assertEqual(self.engine.calls, ["只回答好。"])
        self.assertEqual(runtime.residency_status()["state"], "ready")

    def test_on_demand_profile_does_not_load_during_boot(self):
        runtime = self.runtime(keep_warm=False)
        runtime.prepare_before_capture()
        self.assertIsNone(runtime.runner)

    def test_status_poll_never_waits_for_a_busy_model_state_lock(self):
        runtime=self.runtime();entered=threading.Event();release=threading.Event()
        class Loading:
            calls=0
            @property
            def is_loaded(self):
                self.calls+=1;release.wait(2);return True
            def close(self):pass
        runner=Loading();runtime.runner=runner;runtime.warm_record={'state':'ready'}
        def loading():
            with runtime.runtime_lock:entered.set();release.wait(2)
        with ThreadPoolExecutor(max_workers=1)as pool:
            future=pool.submit(loading);entered.wait(1)
            try:
                start=time.monotonic();status=runtime.residency_status()
                self.assertLess(time.monotonic()-start,.1)
                self.assertTrue(status['busy']);self.assertEqual(runner.calls,0)
            finally:release.set();future.result(timeout=2)

    def test_strict_profile_still_yields_to_camera_work(self):
        runtime=self.runtime(mode='strict')
        runtime.runner=self.engine;self.engine.is_loaded=True
        with self.compute.camera(),runtime.ranking_model()as runner:self.assertIsNone(runner)

    def runtime(self, mode="coexist", keep_warm=False, pressure=lambda: False):
        self.compute = ForegroundCompute()
        self.engine = TextEngine()
        with patch.dict(os.environ, EA_VLM_KEEP_WARM=str(int(keep_warm))):
            runtime = AgentRuntime(
                self.compute,
                pressure,
                runner_factory=lambda: self.engine,
                mode=mode,
                start=False,
            )
        self.addCleanup(runtime.close)
        return runtime

    def test_ranking_only_borrows_hot_engine_and_yields_next_candidate_to_waiting_agent(
        self,
    ):
        pressure = threading.Event()
        runtime = self.runtime(keep_warm=True, pressure=pressure.is_set)
        with runtime.ranking_model() as runner:
            self.assertIsNone(runner)
        self.assertIsNone(runtime.runner)
        runtime.enable_residency()
        runtime._tick()
        with self.compute.camera(), runtime.ranking_model() as runner:
            self.assertIs(runner,self.engine)
        with self.compute, runtime.ranking_model() as runner:
            self.assertIsNone(runner)
        with runtime.ranking_model(cancelled=lambda: True) as runner:
            self.assertIsNone(runner)
        pressure.set()
        with runtime.ranking_model() as runner:
            self.assertIsNone(runner)
        pressure.clear()
        agent_entered, agent_exit = threading.Event(), threading.Event()

        def user():
            with runtime.foreground_model() as owned:
                self.assertIs(owned, self.engine)
                agent_entered.set()
                self.assertTrue(agent_exit.wait(2))

        with ThreadPoolExecutor(max_workers=1) as pool:
            with runtime.ranking_model() as runner:
                self.assertIs(runner, self.engine)
                waiting = pool.submit(user)
                self.assertFalse(agent_entered.wait(0.03))
                self.assertFalse(runtime.ranking_cancelled())
            self.assertTrue(agent_entered.wait(1))
            try:
                with runtime.ranking_model() as runner:
                    self.assertIsNone(runner)
            finally:
                agent_exit.set()
            waiting.result(1)
        with runtime.ranking_model() as runner:
            self.assertIs(runner, self.engine)
        self.assertEqual(self.engine.calls, ["只回答好。"])

    def test_startup_probe_stays_resident_for_real_task_and_no_job_endpoints_remain(
        self,
    ):
        pressure = threading.Event()
        runtime = self.runtime(keep_warm=True, pressure=pressure.is_set)
        self.assertFalse(
            any(
                hasattr(runtime, n)
                for n in (
                    "submit",
                    "review_alert",
                    "notify_alert",
                    "cancel",
                    "status",
                    "_claim",
                    "_execute",
                )
            )
        )
        runtime._tick()
        self.assertFalse(self.engine.calls)
        runtime.enable_residency()
        runtime._tick()
        runtime._tick()
        self.assertEqual(runtime.residency_status()["source"], "startup_probe")
        with runtime.foreground_model() as runner:
            runner.text("创建快递提醒", cancelled=runtime.foreground_cancelled)
            self.assertIs(runner, self.engine)
        self.assertEqual(self.engine.calls, ["只回答好。", "创建快递提醒"])
        runtime.last_run = 0
        runtime._tick()
        self.assertTrue(self.engine.is_loaded)
        runtime.pressure_seconds = 0
        pressure.set()
        runtime._tick()
        self.assertTrue(self.engine.is_loaded)
        self.assertFalse(runtime.foreground_cancelled())
        with runtime.ranking_model() as runner:
            self.assertIsNone(runner)
        pressure.clear()
        runtime.next_warm = 0
        runtime._tick()
        self.assertTrue(self.engine.is_loaded)

    def test_congestion_or_native_exit_discards_engine_and_restores_cold_memory_budget(
        self,
    ):
        pressure = threading.Event()
        runtime = self.runtime(pressure=pressure.is_set)
        runtime.pressure_seconds = 0
        with runtime.foreground_model() as runner:
            runner.text("task", cancelled=runtime.foreground_cancelled)
            pressure.set()
            self.assertTrue(runtime.foreground_cancelled())
        self.assertIsNone(runtime.runner)
        pressure.clear()
        with runtime.foreground_model() as runner:
            runner.text("task", cancelled=runtime.foreground_cancelled)
            runner.close()  # Native error caught and surfaced by the Agent.
        self.assertIsNone(runtime.runner)
        self.assertEqual(runtime.next_memory_check, 0)
        runtime.close()
        with self.assertRaisesRegex(RuntimeError, "停止"), runtime.foreground_model():
            self.fail("closed engine admitted a task")

    def test_strict_owns_clip_lock_and_accounts_for_real_native_allocation_once(self):
        runtime = self.runtime(mode="strict")
        runtime.npu_reserve = 256 * 1024**2
        runtime.cold_budget = 2500 * 1024**2

        def profile():
            used = (3500 if self.engine.is_loaded else 500) * 1024**2
            return f"| {used:#x} | {used:#x} | 0x100000000 |"

        entered = threading.Event()

        def clip_request():
            with self.compute:
                entered.set()

        with (
            patch("visual_jobs.Path.read_text", side_effect=profile),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            with runtime.foreground_model() as runner:
                runner.text("task", cancelled=runtime.foreground_cancelled)
                runtime.next_memory_check = 0
                self.assertFalse(runtime.foreground_cancelled())
                waiter = pool.submit(clip_request)
                self.assertFalse(entered.wait(0.02))
            waiter.result(1)
        self.assertFalse(self.engine.is_loaded)

    def test_coexist_keeps_clip_accessible_while_user_agent_owns_native(self):
        runtime = self.runtime()
        entered = threading.Event()

        def clip_request():
            with self.compute.camera():
                entered.set()

        with ThreadPoolExecutor(max_workers=1) as pool, runtime.foreground_model():
            pool.submit(clip_request).result(1)
        self.assertTrue(entered.is_set())
