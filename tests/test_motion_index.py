"""Exercise the live motion index and its SQLite gallery without a model or camera."""

import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from event_detector import PROMPTS
from event_store import EventStore
from motion_index import MotionIndexer


class FixedClip:
    def __init__(self):
        self.image_calls = 0
        self.image_index = 0
        self.text_calls = 0

    def image_bytes(self, _jpeg):
        self.image_calls += 1
        return self.vector(self.image_index)

    def text(self, text):
        self.text_calls += 1
        return self.vector(
            0 if text in (PROMPTS["holding"], PROMPTS["carrying"]) else 1
        )

    @staticmethod
    def vector(index):
        v = np.zeros(512, dtype=np.float32)
        v[index] = 1
        return v


class MotionIndexTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.clip = FixedClip()
        self.index = MotionIndexer(self.clip)
        self.store = EventStore(folder.name, self.clip)
        frame = io.BytesIO()
        Image.new("RGB", (96, 54), "blue").save(frame, format="JPEG")
        self.jpeg = frame.getvalue()

    def sample(self, offset, *, moving=True, task=False, generation=0, interval=1, plan=None):
        info = {
            "offset": offset,
            "timestamp": 1000 + offset,
            "motion": 0.1 if moving else 0.0,
            "image_interval_seconds": interval,
        }
        result = self.index.observe(
            self.jpeg, info, alert_enabled=task, alert_generation=generation, task_plan=plan
        )
        # Only the media handoff is stubbed. Storage, search and alert IDs are real.
        mp4_header = b"\x00\x00\x00\x14ftypisom\x00\x00\x00\x00isom"
        for event in (result["event"], *result["extra_events"]):
            if event:
                self.store.save_event("office", event, mp4_header)
        return result

    def test_long_still_scene_never_encodes_or_creates_an_event(self):
        for t in range(120):
            self.sample(t, moving=False)
        self.assertIsNone(self.index.flush()["event"])
        self.assertEqual((self.clip.image_calls, self.clip.text_calls), (0, 0))
        self.assertEqual(self.store.list_events(), [])

    def test_single_motion_sample_without_task_is_saved_and_searchable(self):
        self.sample(1)
        for t in range(2, 15):
            self.sample(t, moving=False)
        self.assertEqual((self.clip.image_calls, self.clip.text_calls), (1, 0))
        (event,) = self.store.list_events("office")
        self.assertEqual((event["event_type"], event["has_alert"]), ("motion", False))
        (frame,) = self.store.detail(event["id"])["evidence"]
        self.assertEqual(frame["indexed_regions"], ["frame"])
        self.assertEqual(
            (self.store.data / Path(frame["image"].lstrip("/"))).read_bytes(), self.jpeg
        )
        (match,) = self.store.search(image=self.jpeg, camera_id="office")["hits"]
        self.assertEqual(match["id"], event["id"])
        self.assertAlmostEqual(match["score"], 1.0)

    def test_pausing_task_keeps_the_in_progress_motion_event(self):
        self.sample(0, task=True, generation=1)
        self.sample(1, task=False, generation=2)
        self.sample(2, task=False, generation=2)
        (event,) = self.store.list_events()
        self.assertEqual((event["start_offset"], event["end_offset"]), (0, 2))
        self.assertEqual((event["event_type"], event["alerts"]), ("motion", []))
        self.assertEqual(self.clip.image_calls, 3)

    def test_enabled_task_links_one_alert_and_shares_its_image_encodes(self):
        self.sample(0, task=True, generation=1)
        self.sample(0.25, task=True, generation=1)
        self.sample(1, task=True, generation=1)
        self.assertEqual(self.clip.image_calls, 2)
        (event,) = self.store.list_events("office")
        (alert,) = self.store.list_alerts(after_id=0)
        self.assertEqual(
            (event["event_type"], alert["event_id"], alert["type"]),
            ("motion", event["id"], "parcel"),
        )
        retry = self.store.attach_alert("office", event["alerts"][0])
        self.assertEqual(retry["alert_id"], alert["alert_id"])
        self.assertEqual(self.store.list_alerts(after_id=alert["alert_id"]), [])

    def test_generic_task_reuses_motion_features_once_and_keeps_its_captions(self):
        plan = {"version": 1, "condition": "有人穿着蓝色上衣", "negative_condition": "有人穿着红色上衣"}
        texts = []
        def text(caption):
            texts.append(caption)
            return self.clip.vector(0 if caption == plan["condition"] else 1)
        self.clip.text = text
        args = dict(task=True, generation=7, interval=2, plan=plan)
        self.assertIsNone(self.sample(0, **args)["event"])
        self.assertIsNone(self.sample(1, **args)["event"])
        result = self.sample(2, **args)
        (alert,) = result["event"]["alerts"]
        self.assertEqual(result["event"]["event_type"], "motion")
        self.assertEqual((alert["type"], alert["label"], alert["generation"]), ("semantic", plan["condition"], 7))
        self.assertEqual(alert["negative_condition"], plan["negative_condition"])
        self.assertEqual(alert["scores"], {"positive": 1.0, "counter": 0.0, "margin": 1.0})
        self.assertEqual(alert["evidence_offsets"], [0, 2])
        self.assertEqual(self.clip.image_calls, 2)
        # A long gap alone cannot rearm the task. Observe actual counterexamples for the cooldown.
        self.assertIsNone(self.sample(10, **args)["alert"])
        self.clip.image_index = 1
        for t in (12, 14, 16, 18):
            self.sample(t, **args)
        self.clip.image_index = 0
        self.sample(20, **args)
        self.assertEqual(self.sample(22, **args)["event"]["alerts"][0]["type"], "semantic")
        self.assertEqual(texts, [plan["condition"], plan["negative_condition"]])

    def test_different_plans_cannot_combine_frames_or_reset_basic_motion(self):
        first = {"version": 1, "condition": "出现一个背包", "negative_condition": "出现一只手提袋"}
        second = {"version": 1, "condition": "有人撑着雨伞", "negative_condition": "行人两手空空"}
        self.clip.text = lambda s: self.clip.vector(int(s in (first["negative_condition"], second["negative_condition"])))
        self.sample(0, task=True, generation=7, plan=first)
        self.assertIsNone(self.sample(1, task=True, generation=7, plan=second)["event"])
        result = self.sample(2, task=True, generation=7, plan=second)
        (alert,) = result["event"]["alerts"]
        self.assertEqual(alert["label"], second["condition"])
        self.assertEqual(alert["evidence_offsets"], [1, 2])
        self.assertEqual(result["event"]["start_offset"], 0)
        self.assertEqual(self.clip.image_calls, 3)

    def test_counterexample_or_pause_drops_pending_semantic_alert(self):
        plan = {"version": 1, "condition": "一辆自行车经过", "negative_condition": "空荡的道路"}
        self.clip.text = lambda s: self.clip.vector(int(s == plan["negative_condition"]))
        for timestamp, visual, enabled in [(0, 0, True), (1, 1, True), (2, 0, True), (3, 0, False)]:
            self.clip.image_index = visual
            self.sample(timestamp, task=enabled, generation=1 if enabled else 2, plan=plan)
        (basic,) = self.store.list_events()
        self.assertEqual((basic["event_type"], basic["alerts"]), ("motion", []))
        self.assertIsNone(self.index.flush()["alert"])

    def test_still_door_is_observed_at_two_second_slots_and_only_alerts_once(self):
        plan = {"version": 1, "condition": "一扇敞开的门", "negative_condition": "一扇关闭的门"}
        self.clip.text = lambda s: self.clip.vector(int(s == plan["negative_condition"]))
        events = []
        for t in range(65):
            result = self.sample(t, moving=False, task=True, generation=4, interval=2,
                                 plan=plan)
            if result["event"]:
                events.append(result["event"])
            self.assertFalse(result["extra_events"])
        self.assertEqual(self.clip.image_calls, 33)
        (event,) = events
        (alert,) = event["alerts"]
        (stored,) = self.store.list_events("office")
        (stored_alert,) = self.store.list_alerts()
        self.assertEqual((stored["event_type"], stored["id"], stored_alert["label"]),
                         ("semantic", stored_alert["event_id"], plan["condition"]))
        self.assertEqual((event["event_type"], event["label"], alert["generation"]),
                         ("semantic", plan["condition"], 4))
        self.assertEqual(alert["evidence_offsets"], [0, 2])
        self.assertEqual([(f["scores"]["source"], f["scores"]["motion"]) for f in event["evidence"]],
                         [("frame", 0.0), ("frame", 0.0)])
        self.assertIsNone(self.index.flush()["event"])

    def test_quiet_frame_can_seal_real_motion_and_publish_separate_semantic_evidence(self):
        plan = {"version": 1, "condition": "路边停着汽车", "negative_condition": "路边空无一物"}
        self.clip.text = lambda s: self.clip.vector(int(s == plan["negative_condition"]))
        args = dict(task=True, generation=2, plan=plan)
        self.clip.image_index = 1
        self.sample(0, moving=True, **args)
        self.clip.image_index = 0
        self.sample(1, moving=False, **args)
        result = self.sample(2, moving=False, **args)
        ordinary, (semantic,) = result["event"], result["extra_events"]
        self.assertEqual((ordinary["event_type"], ordinary["alerts"]), ("motion", []))
        self.assertEqual([r["offset"] for r in ordinary["evidence"]], [0])
        self.assertEqual((semantic["event_type"], semantic["alerts"][0]["evidence_offsets"]),
                         ("semantic", [1, 2]))
        self.assertEqual(self.clip.image_calls, 3)
        self.assertCountEqual([r["event_type"] for r in self.store.list_events("office")], ["motion", "semantic"])
        # The ordinary episode expires after quiet_gap. Its lifecycle cannot rearm the semantic task.
        for t in (3, 4, 5, 6, 7, 8, 9):
            self.assertIsNone(self.sample(t, moving=False, **args)["event"])

    def test_two_catchup_encodes_support_a_temporal_alert(self):
        for t in (0, 1.04, 2.08, 3.12, 4.16):
            self.sample(t, task=True, generation=1, interval=4)
        self.assertEqual(self.clip.image_calls, 2)
        (alert,) = self.store.list_alerts(after_id=0)
        self.assertEqual(alert["evidence_offsets"], [0, 4.16])


if __name__ == "__main__":
    unittest.main()
