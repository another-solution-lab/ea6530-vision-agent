import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from clip_backend import ClipBackend
from clip_runtime.profiles import FP16
from event_detector import PROMPTS
from event_workbench import ForegroundCompute, ScheduledClip, Workbench, AnalysisClip


class TestClipWarmup(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        model_root = Path(self.folder.name)
        (model_root / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n")
        (model_root / "CNCLIP.sha256").write_text("".join(f"{h}  {n}\n" for n, h in FP16.hashes.items()))
        self.image_session, self.text_session = Mock(), Mock()
        self.vec = np.ones(512, dtype=np.float32)
        for sess in (self.image_session, self.text_session):
            sess.run.return_value = self.vec
        with patch("clip_backend.OnnxSession", side_effect=(self.image_session, self.text_session)):
            self.backend = ClipBackend("onnx-cpu", model_dir=model_root)
        self.addCleanup(self.backend.close)
        self.inputs = []

        def image_input(path):
            with Image.open(path) as image:
                self.inputs.append((path, image.size, image.getpixel((112,112))))
            return np.zeros((1,3,224,224), dtype=np.float32)
        self.backend.preprocess = image_input
        self.compute = ForegroundCompute()
        self.clip = ScheduledClip(self.backend, self.compute)
        self.addCleanup(self.clip.stop_warmup)

    def test_real_request_satisfies_warmup_and_background_yields(self):
        self.assertEqual(self.backend.encoder_readiness(), dict(image_ready=False, text_ready=False))
        self.clip.text(PROMPTS["person"])
        with patch.dict(os.environ, EA_VLM_KEEP_WARM="1"), self.compute:
            self.clip.enable_warmup()
            self.assertEqual(self.clip.warmup_status()["state"], "warming")
            self.assertTrue(self.clip.warmup_status()["text_ready"])
            self.assertFalse(self.inputs)
        self.clip._warm_thread.join(3)
        self.assertEqual(self.clip.warmup_status(), dict(enabled=True, state="ready", error=None,
                                                        image_ready=True, text_ready=True))
        self.clip.text(PROMPTS["person"])
        self.assertEqual(self.text_session.run.call_count, 1)
        self.assertEqual(self.image_session.run.call_count, 1)
        path, size, rgb = self.inputs[0]
        self.assertFalse(Path(path).exists())
        self.assertEqual((size,rgb), ((224,224),(114,114,114)))

    def test_analysis_crop_uses_same_encoder_without_claiming_foreground_search(self):
        observed=[]
        def image(path):
            observed.append((self.compute.demanded('coexist'),self.compute.demanded('strict')))
            return self.vec
        self.backend.image=image
        analysis=AnalysisClip(self.clip)
        np.testing.assert_array_equal(analysis.image('frame.jpg'),self.vec)
        self.assertEqual(observed,[(False,True)])
        self.clip.image('query.jpg')
        self.assertEqual(observed[-1],(True,True))

    def test_failed_encode_retries_and_shutdown_can_cancel_before_inference(self):
        first = threading.Event()
        def run(x):
            if not first.is_set():
                first.set()
                return np.zeros(512, np.float32)
            return self.vec
        self.image_session.run.side_effect = run
        with patch.dict(os.environ, EA_VLM_KEEP_WARM="1"):
            self.clip.enable_warmup()
        self.assertTrue(first.wait(2))
        self.assertFalse(self.backend.encoder_readiness()["image_ready"])
        self.clip._warm_thread.join(3)
        self.assertEqual(self.clip.warmup_status()["state"], "ready")
        self.assertEqual(self.text_session.run.call_count, 1)
        self.assertEqual(self.image_session.run.call_count, 2)

    def test_flag_off_and_stop_before_slot_do_not_infer(self):
        with patch.dict(os.environ, EA_VLM_KEEP_WARM="0"):
            self.clip.enable_warmup()
        self.assertEqual(self.clip.warmup_status()["state"], "disabled")
        with patch.dict(os.environ, EA_VLM_KEEP_WARM="1"), self.compute:
            self.clip.enable_warmup()
            self.clip.stop_warmup()
            self.assertFalse(self.clip._warm_thread.is_alive())
        self.text_session.run.assert_not_called()
        self.image_session.run.assert_not_called()

    def test_workbench_runs_probes_without_cameras_events_or_model_jobs(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, EA_VLM_KEEP_WARM="1"), \
             patch("event_workbench.ClipBackend", return_value=self.backend), \
             patch("event_workbench.AgentRuntime") as runtime:
            engine = Workbench(Path(temp)/"data", Path(temp)/"private")
            try:
                engine.clip._warm_thread.join(3)
                self.assertEqual(engine.clip.warmup_status()["state"], "ready")
                runtime.return_value.enable_residency.assert_called_once_with()
                self.assertFalse(engine.feeds)
                with engine.store.db() as db:
                    self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name LIKE 'visual_%'").fetchone())
                    for table in ("events","event_alerts"):
                        self.assertEqual(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0],0)
            finally:
                engine.close()


if __name__ == "__main__":
    unittest.main()
