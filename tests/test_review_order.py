import io
import unittest

from PIL import Image

from review_order import prioritize_color_candidates


QUERY = "穿蓝色衣服背着斜挎包的人"


def jpeg(color):
    image = io.BytesIO()
    Image.new("RGB", (320, 180), color).save(image, "JPEG")
    return image.getvalue()


class ReviewOrderTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(clip_rank=i, event_id=300-i, camera_id="door",
                          image=f"/media/events/{i:032x}/frame-1.jpg") for i in range(1, 21)]
        self.ranks = list(range(1, 21))
        self.gray = jpeg("gray")
        self.blue = jpeg("royalblue")
        self.opened = []

    def open_media(self, folder, name):
        rank = int(folder, 16)
        self.opened.append(rank)
        return io.BytesIO(self.blue if rank == 20 else self.gray)

    def test_protect_twelve_and_interleave_all_original_ranks(self):
        result = prioritize_color_candidates(QUERY, reversed(self.rows), self.open_media)
        self.assertEqual(result[:14], self.ranks[:13] + [20])
        self.assertEqual(sorted(result), self.ranks)
        self.assertEqual(self.opened, self.ranks)

    def test_noncompound_extra_constraint_or_small_job_uses_no_images(self):
        for text, rows in [(QUERY, self.rows[:12]), ("穿蓝色上衣的人", self.rows),
                           ("穿蓝色衣服背着斜挎包并且跑步的人", self.rows),
                           ("背双肩包的人", self.rows), ("穿黑色上衣背双肩包的人", self.rows)]:
            self.assertEqual(prioritize_color_candidates(text, rows, self.open_media),
                             [r["clip_rank"] for r in rows])
        self.assertFalse(self.opened)

    def test_invalid_reference_and_missing_media_keep_candidates(self):
        self.rows[-1]["image"] = "/media/events/../../etc/private.jpg"
        def missing(folder, name):
            self.opened.append(folder)
            if len(self.opened) % 2:
                raise FileNotFoundError
            return io.BytesIO(b"invalid jpeg")
        self.assertEqual(prioritize_color_candidates(QUERY, self.rows, missing), self.ranks)
        self.assertEqual(len(self.opened), 19)

    def test_stops_between_images_and_closes_stream(self):
        stream = io.BytesIO(self.blue)
        called = []
        def opener(folder, name):
            called.append(name)
            return stream
        with self.assertRaises(InterruptedError):
            prioritize_color_candidates(QUERY, self.rows, opener, cancelled=lambda: bool(called))
        self.assertTrue(stream.closed)
        self.assertEqual(len(called), 1)


if __name__ == "__main__":
    unittest.main()
