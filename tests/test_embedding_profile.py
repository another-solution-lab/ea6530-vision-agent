from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from clip_runtime.profiles import A16W8, FP16
from event_store import EventStore
from tools import reindex_clip


class EmbeddingProfileTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name)
        # This test targets the database guard independently of model assets.
        assets = patch("event_store.anchors_for", return_value=None)
        assets.start()
        self.addCleanup(assets.stop)

    def open_store(self, profile):
        encoder = SimpleNamespace(raw=SimpleNamespace(model_id=profile.model_id))
        return EventStore(self.data, encoder)

    def model_ids(self, store):
        with store.db() as db:
            return [row[0] for row in db.execute("SELECT model_id FROM event_embedding_profile")]

    def save_frame_event(self, store, kind, timestamp):
        frame = dict(timestamp=timestamp, offset=1, scores={}, jpeg=kind.encode(),
                     vector=np.ones(512, dtype=np.float32))
        event = dict(event_type="motion", source_kind=kind, start=timestamp, end=timestamp,
                     peak=timestamp, start_offset=1, end_offset=1, peak_offset=1, scores={},
                     thresholds={}, reason="motion", state="recorded", evidence=[frame])
        store.save_event("test-camera", event, b"\x00\x00\x00\x14ftypisom\x00\x00\x00\x00isom")

    def test_new_library_persists_model_across_reopen(self):
        first = self.open_store(A16W8)
        self.assertEqual(self.model_ids(first), [A16W8.model_id])
        self.assertEqual(self.model_ids(self.open_store(A16W8)), [A16W8.model_id])

    def test_marked_library_rejects_other_model_even_when_empty(self):
        original = self.open_store(A16W8)
        with self.assertRaisesRegex(RuntimeError, "重新编码"):
            self.open_store(FP16)
        self.assertEqual(self.model_ids(original), [A16W8.model_id])

    def test_populated_unmarked_library_requires_reindex_before_a16w8(self):
        legacy = self.open_store(FP16)
        self.save_frame_event(legacy, "rtsp", 1)
        with legacy.db() as db:
            original_vector = db.execute("SELECT vec FROM evidence").fetchone()[0]
            db.execute("DROP TABLE event_embedding_profile")

        with self.assertRaisesRegex(RuntimeError, "重新编码"):
            self.open_store(A16W8)
        restored = self.open_store(FP16)
        self.assertEqual(self.model_ids(restored), [FP16.model_id])
        with restored.db() as db:
            self.assertEqual(db.execute("SELECT vec FROM evidence").fetchone()[0], original_vector)

    def test_failed_reindex_leaves_source_unchanged_and_retry_publishes_every_row(self):
        source = self.open_store(FP16)
        self.save_frame_event(source, "rtsp", 1)
        self.save_frame_event(source, "sample", 2)
        output = self.data / "new.sqlite3"
        vector = np.zeros(512, dtype="<f4")
        vector[0] = 1
        fake = Mock(model_id=A16W8.model_id)
        fake.image_bytes.side_effect = [vector, RuntimeError("encoding interrupted")]
        with (
            patch.object(reindex_clip, "ClipBackend", return_value=fake),
            patch.object(reindex_clip, "anchors_for", return_value=([], np.empty((0, 512)))),
            patch.object(reindex_clip.subprocess, "run", return_value=SimpleNamespace(returncode=3)),
        ):
            with self.assertRaisesRegex(RuntimeError, "encoding interrupted"):
                reindex_clip.reindex(self.data, output, self.data)
            self.assertFalse(output.exists())
            self.assertFalse(list(self.data.glob(".clip-reindex-*")))
            fake.close.assert_called_once()
            fake.image_bytes.side_effect = [vector, vector]
            result = reindex_clip.reindex(self.data, output, self.data)

        self.assertEqual(result["evidence"], 2)
        with sqlite3.connect(output) as migrated:
            self.assertEqual(migrated.execute("SELECT model_id FROM event_embedding_profile").fetchone(), (A16W8.model_id,))
            self.assertEqual(migrated.execute("SELECT vec FROM evidence ORDER BY id").fetchall(), [(vector.tobytes(),)] * 2)
            self.assertEqual(migrated.execute("PRAGMA integrity_check").fetchone(), ("ok",))
        self.assertEqual(self.model_ids(source), [FP16.model_id])
        with source.db() as db:
            self.assertTrue(all(np.count_nonzero(np.frombuffer(row[0], dtype="<f4")) == 512
                                for row in db.execute("SELECT vec FROM evidence")))


if __name__ == "__main__":
    unittest.main()
