"""Actual SQLite + Workbench + HTTP + session worker, with CPU fixtures for the two encoders and screening."""

from io import BytesIO
import json
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
from event_store import EventStore
from event_workbench import Workbench
from search_ranking import SearchRanking
from server import Handler, Server


class FrozenSearchHTTP(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.weak = np.zeros(512, dtype="<f4")
        self.weak[1] = 1
        self.strong = np.zeros(512, dtype="<f4")
        self.strong[0] = 1
        self.encoder = Mock()
        self.encoder.text.return_value = self.strong
        self.store = EventStore(self.dir, self.encoder)
        with self.store.db() as db:
            for i in range(1, 128):
                self.seed(
                    db,
                    i,
                    "office" if i <= 125 else "other",
                    "sample" if i == 125 else "rtsp",
                )
        self.encoder.text.reset_mock()
        self.work = Workbench.__new__(Workbench)
        self.work.store = self.store
        self.work.registry = Mock()
        self.work.registry.all.return_value = [{'id':'office','name':'家门口'}]
        self.work.structured = Mock()
        self.work.structured.search_structured.return_value = None
        self.work.log = Mock()
        self.work.ranker = SearchRanking(self.store, None)
        self.work.ranker._judge = lambda job, hit: (
            int(bool(hit and hit["id"] % 2)),
            {"status": "screened"},
        )
        self.addCleanup(self.work.ranker.close)
        self.hydrated = []
        hydrate = self.store.ranking_hits

        def record(batch):
            self.hydrated.append([c["id"] for c in batch])
            self.assertTrue(
                all("description" not in c and "alerts" not in c for c in batch)
            )
            return hydrate(batch)

        self.store.ranking_hits = record
        self.http = Server(("127.0.0.1", 0), Handler)
        self.http.engine = self.work
        self.base = f"http://127.0.0.1:{self.http.server_port}/api"
        threading.Thread(
            target=self.http.serve_forever, kwargs={"poll_interval": 0.015}, daemon=True
        ).start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)

    def seed(self, db, i, camera, source):
        folder = f"{i:032x}"
        db.execute(
            """INSERT INTO events(id,folder,camera_id,camera_name,source_kind,start,end,peak,start_offset,end_offset,peak_offset,
             state,reason,scores,thresholds,peak_file,media_start_offset,media_end_offset,event_type) VALUES(?,?,?,?,?,?,?,?,4,8,4,
             'recorded','camera motion','{}','{}','frame-1.jpg',4,9,'motion')""",
            (i, folder, camera, "相机", source, 100 + i, 102 + i, 100 + i),
        )
        for n, vector, crop in [(1, self.weak, None), (2, self.strong, "crop-2.jpg")]:
            db.execute(
                "INSERT INTO evidence(event,file,timestamp,offset,vec,roi,box,scores,model_crop_file) VALUES(?,?,?,?,?,NULL,?, '{}',?)",
                (
                    i,
                    f"frame-{n}.jpg",
                    99 + i + n,
                    2 + n * 2,
                    vector.tobytes(),
                    "[0,0,5,5]" if crop else "null",
                    crop,
                ),
            )

    def test_deep_search_http_broadens_recall_keeps_scope_and_rejects_image(self):
        # Fast structured search excludes event40; its raw CLIP evidence is the strongest.
        with self.store.db() as db:
            db.execute('UPDATE evidence SET vec=? WHERE event!=40',(self.weak.tobytes(),))
        rows=[dict(id=i)for i in range(1,21)]
        self.work.structured.search_structured.return_value=dict(candidate_rows=rows,candidates=124,
            query='背包的人',filters=dict(camera_id='office',start_ts=100,end_ts=230,event_type=None),
            attributes=[],parsed={},latency_ms=1)
        code,original=self.api('/search',{'text':'背包的人','camera_id':'office','start_ts':100,'end_ts':230})
        self.assertEqual(code,200);source=original['ranking'];self.assertTrue(source['deep_available'])
        calls=[]
        def judge(job,hit):
            calls.append(hit['id']);return int(hit['id']==40)*2,{'status':'screened'}
        self.work.ranker._judge=judge
        code,job=self.api('/search/ranking/'+source['id']+'/deep',{'after':20})
        self.assertEqual(code,200);self.assertTrue(job['deep_search']);final=self.terminal(job)
        self.assertEqual(final['batch_end'],10);self.assertEqual(final['order'],[40]);self.assertEqual(calls[0],40)
        self.assertGreater(final['candidate_count'],20);self.assertFalse(set(calls)&set(source['order']))
        pool=self.work.ranker.jobs[job['id']].candidates
        self.assertTrue(all(r['camera_id']=='office' and r['id']!=125 for r in pool))
        self.assertEqual(self.api('/search/ranking/'+source['id'])[1]['order'],source['order'])
        self.assertEqual(self.api('/search/ranking/'+source['id']+'/deep',{'after':19})[0],400)
        image=self.work.ranker.register_candidates([{'id':1}],method='clip_similarity')
        self.assertFalse(image['deep_available'])
        self.assertEqual(self.api('/search/ranking/'+image['id']+'/deep',{'after':1})[0],400)
        self.assertEqual(self.api('/search/ranking/'+'0'*32+'/deep',{'after':20})[0],404)

    def test_alternate_frames_are_distinct_and_inside_actual_time_range(self):
        result=self.store.search_candidates(text='人',camera_id='office',start_ts=140.5,end_ts=141.5,include_alternates=True)
        event=next(r for r in result['hits']if r['id']==40)
        self.assertEqual(event['deep_frames'],[dict(image='/media/events/'+f'{40:032x}'+'/frame-2.jpg',offset=6.0)])
        result=self.store.search_candidates(text='人',camera_id='office',start_ts=139,end_ts=142,include_alternates=True)
        event=next(r for r in result['hits']if r['id']==40)
        self.assertEqual(len(event['deep_frames']),2);self.assertEqual(len({f['image']for f in event['deep_frames']}),2)

    def test_structured_best_frame_seeks_to_its_actual_offset(self):
        hit=self.store.ranking_hits([{'id':1,'matched_evidence_file':'frame-2.jpg','matched_offset':None}])[0]
        self.assertEqual(hit['matched_offset'],6)
        self.assertEqual(hit['matched_seek'],2)

    def api(self, route, body=None):
        req = Request(
            self.base + route,
            headers={"X-Demo": "1", "Content-Type": "application/json"},
            data=json.dumps(body).encode() if body is not None else None,
        )
        try:
            result = urlopen(req, timeout=3)
        except HTTPError as exc:
            result = exc
        with result:
            return result.status, json.load(result)

    def terminal(self, job):
        end = time.monotonic() + 3
        while job["state"] in ("queued", "running") and time.monotonic() < end:
            time.sleep(0.005)
            code, job = self.api("/search/ranking/" + job["id"])
            self.assertEqual(code, 200)
        self.assertEqual(job["state"], "completed")
        return job

    def test_new_install_has_no_search_settings_and_only_exposes_media_settings(self):
        code, settings = self.api("/settings")
        self.assertEqual(code, 200)
        self.assertEqual(settings["storage"]["media_path"], self.store.storage_settings()["media_path"])
        self.assertNotIn("initial_count", settings)
        self.assertEqual(self.api("/settings/search")[0], 404)
        self.assertEqual(self.api("/settings/search", {"initial_count": 91})[0], 404)
        with self.store.db() as db:
            self.assertIsNone(db.execute(
                "SELECT name FROM sqlite_master WHERE name='event_search_settings'"
            ).fetchone())
        code, short = self.api("/search", {"text": "门边有人", "camera_id": "other"})
        self.assertEqual(code, 200)
        self.assertEqual(short["ranking"]["batch_end"], 2)
        self.assertFalse(short["ranking"]["has_more"])

    def test_fixed_first_batch_preserves_both_legacy_databases(self):
        location = self.store.storage_settings()["media_path"]
        for old_count, constraint in ((40, "IN (20,40)"), (91, "BETWEEN 20 AND 9007199254740991")):
            with self.subTest(old_count=old_count):
                with self.store.db() as db:
                    db.execute("DROP TABLE IF EXISTS event_search_settings")
                    db.execute(f"""CREATE TABLE event_search_settings (
                        singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                        initial_count INTEGER NOT NULL CHECK(initial_count {constraint}))""")
                    db.execute("INSERT INTO event_search_settings VALUES(1,?)", (old_count,))
                    schema = db.execute(
                        "SELECT sql FROM sqlite_master WHERE name='event_search_settings'"
                    ).fetchone()[0]
                reopened = EventStore(self.dir, self.encoder)
                self.work.store = self.work.ranker.store = reopened
                code, result = self.api("/search", {
                    "text": "门边有人", "camera_id": "office", "initial_count": old_count, "limit": 80,
                })
                self.assertEqual(code, 200)
                self.assertEqual(result["candidates"], 124)
                self.assertEqual(result["ranking"]["batch_end"], 20)
                self.assertEqual(len(result["hits"]), 20)
                self.terminal(result["ranking"])
                self.assertEqual(self.api("/settings/search", {"initial_count": 80})[0], 404)
                self.assertEqual(reopened.storage_settings()["media_path"], location)
                with reopened.db() as db:
                    self.assertEqual(db.execute("SELECT initial_count FROM event_search_settings").fetchone()[0], old_count)
                    self.assertEqual(db.execute(
                        "SELECT sql FROM sqlite_master WHERE name='event_search_settings'"
                    ).fetchone()[0], schema)

    def test_full_frozen_gallery_is_paged_beyond_100_without_loading_hidden_cards_or_reencoding(
        self,
    ):
        code, first = self.api(
            "/search",
            {
                "text": "门边有人",
                "camera_id": "office",
                "start_ts": 101,
                "end_ts": 280,
                "event_type": "motion",
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(first["candidates"], 124)
        state = first["ranking"]
        self.assertEqual(first["hits"], state["hits"])
        self.assertEqual(len(first["hits"]), 20)
        self.assertEqual(state["candidate_count"], 124)
        self.assertNotIn("candidates", state)
        self.assertEqual(len(self.hydrated), 1)
        self.assertEqual(self.hydrated[0], list(range(124, 104, -1)))
        self.assertEqual(len(self.work.log.record.call_args.kwargs["matches"]), 20)
        self.assertEqual(self.encoder.text.call_count, 1)
        with self.store.db() as db:
            self.seed(db, 399, "office", "rtsp")
        while True:
            state = self.terminal(state)
            if state["batch_end"] >= 110:
                break
            old = state["batch_end"]
            path = "/search/ranking/" + state["id"] + "/more"
            self.assertEqual(self.api(path, {"after": old - 1})[0], 409)
            code, state = self.api(path, {"after": old})
            self.assertEqual(code, 200)
            self.assertEqual(state["batch_start"], old + 1)
            self.assertEqual(state["batch_end"], old + 10)
            self.assertEqual(self.api(path, {"after": old})[1]["batch_end"], old + 10)
        self.assertEqual(self.encoder.text.call_count, 1)
        self.assertEqual([len(b) for b in self.hydrated], [20] + [10] * 9)
        self.assertEqual(len(set(i for b in self.hydrated for i in b)), 110)
        self.assertEqual(state["accepted_count"], 110)
        self.assertEqual(state["result_kind"], "similarity")
        self.assertEqual(state["screened_count"], 110)
        for h in state["hits"]:
            self.assertTrue(h["matched_image"].endswith("/crop-2.jpg"))
            self.assertTrue(h["image"].endswith("/frame-1.jpg"))
            self.assertEqual(h["matched_seek"], 2)
            self.assertEqual(h["clip_rank"], 125 - h["id"])
            self.assertIn("alerts", h)
        self.assertNotIn(399, state["order"])
        self.assertEqual(
            self.api("/search/ranking/" + "f" * 32 + "/more", {"after": 20})[0], 404
        )
        for body in (
            {},
            {"after": True},
            {"after": -1},
            {"after": 20, "retry": 1},
            {"after": 20, "other": 0},
        ):
            self.assertEqual(self.api(path, body)[0], 400)

    def test_filtered_upload_reuses_one_image_embedding_across_batches_and_honors_time(
        self,
    ):
        self.encoder.image_bytes.return_value = self.strong
        buf = BytesIO()
        Image.new("RGB", (8, 8), "gray").save(buf, "JPEG")
        req = Request(
            self.base
            + "/upload-image?camera_id=office&start_ts=104&end_ts=225&event_type=motion&initial_count=91&limit=80",
            headers={"X-Demo": "1", "Content-Type": "image/jpeg"},
            data=buf.getvalue(),
        )
        with urlopen(req, timeout=3) as res:
            result = json.load(res)
        self.assertEqual(result["ranking"]["batch_end"], 20)
        self.assertEqual(result["hits"], result["ranking"]["hits"])
        state = self.terminal(result["ranking"])
        code, more = self.api(
            "/search/ranking/" + state["id"] + "/more", {"after": 20, "retry": False}
        )
        self.assertEqual(code, 200)
        self.assertEqual(self.terminal(more)["screened_count"], 30)
        self.encoder.image_bytes.assert_called_once_with(buf.getvalue())
        self.encoder.text.assert_not_called()
        self.assertEqual([len(batch) for batch in self.hydrated], [20, 10])

    def test_busy_ranker_returns_only_initial_clip_previews(self):
        self.work.ranker.register_candidates = Mock(side_effect=RuntimeError("fixture busy"))
        with self.assertLogs("event_workbench", level="ERROR"):
            code, resp = self.api("/search", {"text": "这里有人"})
        self.assertEqual(code, 200)
        view = resp["ranking"]
        self.assertEqual(view["state"], "unavailable")
        self.assertEqual(view["hits"], resp["hits"])
        self.assertEqual(len(view["hits"]), 20)
        self.assertEqual(view["accepted_count"], 0)
        self.assertFalse(view["retryable"])
        self.assertEqual(len(self.hydrated), 1)
