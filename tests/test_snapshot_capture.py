import io
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import snapshot_capture as snap


class SnapshotCapture(unittest.TestCase):
    def read_output(self, payload):
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb") as reader:
            with os.fdopen(write_fd, "wb") as writer:
                writer.write(payload)
            return snap._jpeg_from_pipe(reader, time.monotonic() + 1)

    def test_valid_only_complete_bounded_jpeg(self):
        encoded = io.BytesIO()
        Image.new("RGB", (16, 8)).save(encoded, "JPEG")
        payload = encoded.getvalue()
        self.assertEqual(self.read_output(payload), payload)
        with self.assertRaisesRegex(ValueError, "完整"):
            self.read_output(payload[:-2])
        with patch.object(snap, "MAX_WIDTH", 8), self.assertRaisesRegex(ValueError, "尺寸"):
            self.read_output(payload)
        with patch.object(snap, "MAX_BYTES", 32), self.assertRaisesRegex(ValueError, "大小"):
            self.read_output(payload)

    def test_stalled_process_reaped_and_slot_returned(self):
        spawn, children = subprocess.Popen, []

        def stall(_args, **kwargs):
            children.append(spawn(["/bin/sleep", "30"], **kwargs))
            return children[-1]

        with patch.object(snap.subprocess, "Popen", stall), patch.object(snap, "TIMEOUT", .05), \
                patch.dict(os.environ, {"DEMO_FFMPEG": "/unused"}):
            for _ in range(2):
                start = time.monotonic()
                with self.assertRaisesRegex(ValueError, "超时") as err:
                    snap.capture_snapshot("rtsp://user:dummy@127.0.0.1/stream", "tcp")
                self.assertNotIn("dummy", str(err.exception))
                self.assertLess(time.monotonic() - start, 2)
                self.assertIsNotNone(children[-1].returncode)
        self.assertEqual(len(children), 2)


if __name__ == "__main__":
    unittest.main()
