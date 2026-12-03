import queue
import threading
import unittest

from media_runtime.spool import buffered_live_frames


class QwenFrameQueueTests(unittest.TestCase):
    def test_cold_start_overflow_and_return_to_six(self):
        inbox = queue.Queue()
        busy = threading.Event()
        depths, lost = [], []
        recovering = False

        def source():
            while True:
                item = inbox.get()
                if item is None:
                    return
                if isinstance(item, threading.Event):
                    item.set()
                else:
                    yield item

        def depth_changed(n):
            nonlocal recovering
            depths.append(n)
            if n > 6:
                recovering = True
            elif n <= 2:
                recovering = False

        def publish(items):
            checkpoint = threading.Event()
            for i in items:
                inbox.put(i)
            inbox.put(checkpoint)
            self.assertTrue(checkpoint.wait(3))

        frames = buffered_live_frames(
            source(), threading.Event(), depth_changed,
            limit=6, on_drop=lost.append, burst_limit=24,
            burst_active=lambda: busy.is_set() or recovering,
        )
        inbox.put(-1)
        self.assertEqual(next(frames), -1)
        try:
            busy.set()
            publish(range(19))
            self.assertEqual(depths[-1], 19)
            self.assertEqual(lost, [])
            busy.clear()
            publish(range(19, 24))
            self.assertEqual(depths[-1], 24)
            self.assertFalse(lost)
            publish([24, 25])
            self.assertEqual(lost, [0, 1])
            self.assertEqual([next(frames) for _ in range(23)], list(range(2, 25)))
            self.assertFalse(recovering)
            publish(range(26, 32))
            self.assertEqual(lost, [0, 1, 25])
            self.assertEqual(depths[-1], 6)
            self.assertEqual(max(depths), 24)
            self.assertEqual([next(frames) for _ in range(6)], list(range(26, 32)))
        finally:
            inbox.put(None)
            frames.close()
