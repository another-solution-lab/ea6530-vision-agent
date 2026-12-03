"""Integration coverage for trigger-time history and durable-ID notification polling."""

import json
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from event_store import EventStore
from event_workbench import Workbench
from server import Handler, Server


class AlertHistoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = EventStore(Path(temp.name), None)
        http = Server(("127.0.0.1", 0), Handler)
        engine = Workbench.__new__(Workbench)
        engine.store = self.store
        engine.lock = threading.Lock()
        engine.cameras = list
        engine.tasks = list
        engine.clip = SimpleNamespace(backend="fixture", warmup_status=dict)
        engine.agent_runtime = SimpleNamespace(residency_status=dict)
        engine.language = SimpleNamespace(status=dict)
        engine.structured = SimpleNamespace(status=dict)
        http.engine = engine
        self.base = f"http://127.0.0.1:{http.server_port}/api/"
        threading.Thread(target=http.serve_forever, kwargs={"poll_interval": .02}, daemon=True).start()
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)

    def insert(self, camera_id, triggered, source="rtsp"):
        with self.store.db() as db:
            eid = db.execute("SELECT coalesce(max(id),0)+1 FROM events").fetchone()[0]
            db.execute("""INSERT INTO events(id,folder,camera_id,camera_name,source_kind,start,end,peak,
                       start_offset,end_offset,peak_offset,state,reason,scores,thresholds,peak_file)
                       VALUES(?,?,?,?,?,?,?,?,0,1,0,'pending','fixture','{}','{}','fixture.jpg')""",
                       (eid, f"event-{eid}", camera_id, camera_id + "摄像头", source, eid, eid+1, eid))
            return db.execute("INSERT INTO event_alerts(event,type,time,payload) VALUES(?,'parcel',?,'{}')",
                              (eid, triggered)).lastrowid

    def get(self, endpoint="alerts", **query):
        try:
            response = urlopen(self.base + endpoint + "?" + urlencode(query), timeout=2)
        except HTTPError as e:
            response = e
        with response:
            return response.status, json.load(response)

    def test_keyset_same_time_real_sources_and_legacy_id_order(self):
        # The historical store has rows for these cameras, while the registry is empty.
        tie1 = self.insert("已删除", 1700000000.25)
        oldest = self.insert("已停用", 1699999990)
        tie2 = self.insert("已停用", 1700000000.25)
        newest = self.insert("已删除", 1700000001)
        tie3 = self.insert("已删除", 1700000000.25)
        self.insert("样片", 1700000002, source="sample")
        self.assertEqual(self.get("status")[1]["latest_alert_id"], tie3)
        initial = self.get()[1]
        self.assertEqual(set(initial), {"items"})
        self.assertEqual([r["alert_id"] for r in initial["items"]], [tie3, newest, tie2, oldest, tie1])
        tail = self.get(after_id=tie2, limit=10)[1]
        self.assertEqual([r["alert_id"] for r in tail["items"]], [newest, tie3])

        status, page = self.get(order="time", limit=2)
        self.assertEqual(status, 200)
        self.assertEqual([r["alert_id"] for r in page["items"]], [newest, tie3])
        self.assertTrue(page["has_more"])
        self.insert("较新到达", 1700000003)
        # A newly delivered notification whose trigger is older remains discoverable.
        late = self.insert("已删除", 1699999980)
        seen = list(page["items"])
        while page["has_more"]:
            last = page["items"][-1]
            status, page = self.get(order="time", limit=2, before_time=last["time"], before_id=last["alert_id"])
            self.assertEqual(status, 200)
            seen.extend(page["items"])
        self.assertEqual([r["alert_id"] for r in seen], [newest, tie3, tie2, tie1, oldest, late])
        self.assertEqual({r["camera_name"] for r in seen}, {"已删除摄像头", "已停用摄像头"})
        self.assertEqual(self.get(order="time", before_time=seen[-1]["time"], before_id=late)[1],
                         {"items": [], "has_more": False})

    def test_exact_page_default_size_and_index(self):
        self.assertEqual(self.get(order="time")[1], {"items": [], "has_more": False})
        for t in range(20):
            self.insert("离线", t)
        exact_page = self.get(order="time")[1]
        self.assertEqual(len(exact_page["items"]), 20)
        self.assertFalse(exact_page["has_more"])
        self.insert("离线", 20)
        self.assertTrue(self.get(order="time")[1]["has_more"])
        with self.store.db() as db:
            rows = db.execute("EXPLAIN QUERY PLAN " + self.store._alert_query +
                              " AND (a.time, a.id)<(?,?) ORDER BY a.time DESC,a.id DESC LIMIT ?", (5, 1, 21))
            query_plan = " ".join(row["detail"] for row in rows)
            self.assertIn("alert_trigger_time", query_plan)
            self.assertNotIn("TEMP B-TREE", query_plan)

    def test_invalid_cursor_is_a_client_error(self):
        for args in ({"before_time": 1}, {"before_id": 2}, {"before_time": "", "before_id": 1},
                     {"before_id": 1, "before_time": "nan"}, {"before_id": 2**90, "before_time": 10},
                     {"before_id": 0, "before_time": 10}, {"limit": "one"}, {"after_id": 4}):
            with self.subTest(args=args):
                self.assertEqual(self.get(order="time", **args)[0], 400)


if __name__ == "__main__":
    unittest.main()
