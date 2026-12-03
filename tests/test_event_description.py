from tempfile import TemporaryDirectory
import unittest

from clip_backend import MODEL_ID
from event_description import VERSION, anchors_for, describe
from event_store import EventStore


class NoModelCalls:
    model_id = MODEL_ID

    def text(self, _):
        raise AssertionError("a description invoked the text encoder")

    def image(self, _):
        raise AssertionError("a description invoked the image encoder")


class EventDescriptionTests(unittest.TestCase):
    def setUp(self):
        self.clip = NoModelCalls()
        self.anchors = anchors_for(self.clip)
        self.assertIsNotNone(self.anchors)
        keys, vectors = self.anchors
        self.people = vectors[keys.index("person2")]

    def frame(self, t, **kwargs):
        return dict(
            offset=t,
            timestamp=100 + t,
            vector=self.people,
            scores={"motion": 0.12},
            **kwargs,
        )

    def test_requires_distinct_times_and_views(self):
        pairs = [
            [self.frame(1), self.frame(1)],
            [self.frame(1), self.frame(1.25)],
            [self.frame(1), self.frame(2, model_crop=b"roi")],
        ]
        for frames in pairs:
            self.assertFalse(
                describe(frames, self.anchors)["description_evidence"]["labels"]
            )
        measured = describe([self.frame(1), self.frame(2)], self.anchors)[
            "description_evidence"
        ]
        self.assertEqual(measured["labels"][0]["id"], "person")
        self.assertEqual(measured["labels"][0]["support"], 2)

    def test_unknown_weights_and_sparse_evidence_use_motion_only(self):
        f = self.frame(4, keyframe={"motion_box": [0.07, 0.2, 0.25, 0.8]})
        evidence = describe([f], None)["description_evidence"]
        self.assertEqual(
            (evidence["activity_region"], evidence["motion_peak"]), ("左侧", 0.12)
        )
        self.assertEqual(evidence["labels"], [])
        self.assertIsNone(anchors_for(object()))

    def test_saved_and_historical_descriptions_with_no_encoder_calls(self):
        with TemporaryDirectory() as d:
            s = EventStore(d, self.clip)
            f = self.frame(0, jpeg=b"evidence")
            event = dict(
                event_type="motion",
                evidence=[f],
                start=100,
                end=100,
                peak=100,
                start_offset=0,
                end_offset=0,
                peak_offset=0,
                state="recorded",
                scores={"peak_motion": 0.12},
                thresholds={},
                reason="motion",
                source_kind="test",
            )
            eid = s.save_event(
                "test", event, b"\x00\x00\x00\x14ftypisom\x00\x00\x00\x00isom"
            )
            saved = s.detail(eid)["description"]
            self.assertEqual(
                s.search(camera_id="test")["hits"][0]["description"], saved
            )
            with s.db() as db:
                db.execute(
                    "UPDATE events SET description_data=NULL,description_version=0"
                )
                db.execute("DELETE FROM event_description_progress")
            reopened = EventStore(d, self.clip)
            reopened._description_worker.join(2)
            self.assertFalse(reopened._description_worker.is_alive())
            restored = reopened.list_events()[0]
            self.assertEqual(restored["description"], saved)
            self.assertEqual(restored["description_evidence"]["version"], VERSION)
