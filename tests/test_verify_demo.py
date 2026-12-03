"""Drive the deployment acceptance script against the actual HTTP handler with CPU fixtures."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest

from PIL import Image
from server import Handler, Server
from tools.verify_demo import check


class DeploymentAcceptance(unittest.TestCase):
    def test_text_and_uploaded_image_use_current_ranker_and_raw_alerts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (16, 12)).save(root / "frame-1.jpg")
            jpeg = (root / "frame-1.jpg").read_bytes()
            (root / "event.mp4").write_bytes(b"\0\0\0\x18ftypisom" + bytes(50))
            model = "InternVL3.5-1B/fixture"
            folder = "a" * 32
            prefix = "/media/events/" + folder + "/"
            done = {}
            calls = []

            def search(*, text="", image=None, **kwargs):
                kind = "image" if image is not None else "text"
                if image is not None:
                    self.assertEqual(image, jpeg)
                calls.append(kind)
                job = ("1" if kind == "text" else "2") * 32
                hits = [
                    dict(id=i, camera_name="入口", score=1.0, clip_rank=r)
                    for r, i in enumerate((11, 12), 1)
                ]
                init = dict(
                    id=job,
                    state="queued",
                    percent=0,
                    order=[11, 12],
                    hits=hits,
                    candidate_count=2,
                    batch_start=1,
                    batch_end=2,
                    screened_count=0,
                    accepted_count=0,
                    batch_added=0,
                    has_more=False,
                    method="clip_then_internvl_filter",
                )
                chosen = hits[1:] if kind == "image" else []
                done[job] = dict(
                    init,
                    state="completed",
                    percent=100,
                    order=[h["id"] for h in chosen],
                    hits=chosen,
                    screened_count=2,
                    accepted_count=len(chosen),
                    batch_added=len(chosen),
                )
                return dict(hits=hits, candidates=2, ranking=init)

            cam = dict(
                id="cam",
                name="入口",
                status="online",
                preview_url="/api/camera/cam/preview.jpg",
            )
            store = SimpleNamespace(
                detail=lambda _: dict(
                    video=prefix + "event.mp4",
                    evidence=[dict(image=prefix + "frame-1.jpg")],
                ),
                open_media_file=lambda _folder, name: (root / name).open("rb"),
                list_alerts=lambda **_: [dict(alert_id=2, event_id=11)],
            )
            srv = Server(("127.0.0.1", 0), Handler)
            srv.engine = SimpleNamespace(
                status=lambda: dict(
                    backend="ea6530-npu",
                    language=dict(model=model, models={model: True}),
                    cameras=[cam],
                    tasks=[],
                    events=[{"id": 11}],
                    capacity={},
                ),
                preview=lambda _id: jpeg,
                live_streams=lambda: {
                    "cam": dict(ready=True, mime="video/mp4", epoch=2, key=3)
                },
                live_segment=lambda _cid, _epoch, seq: (
                    b"ftyp" if seq is None else b"moof"
                ),
                store=store,
                search=search,
                ranker=SimpleNamespace(status=done.__getitem__),
                log=SimpleNamespace(recent=lambda **_: [{}]),
            )
            t = Thread(
                target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
            )
            t.start()
            try:
                result = check(f"http://127.0.0.1:{srv.server_port}", 5)
            finally:
                srv.shutdown()
                srv.server_close()
                t.join()
            self.assertEqual(calls, ["text", "image"])
            self.assertTrue(result["clip_range_ok"])
            self.assertEqual(result["raw_alerts_checked"], 1)
            self.assertEqual(result["rankings"]["text"]["final_order"], [])
            self.assertEqual(result["rankings"]["image"]["final_order"], [12])
            self.assertEqual(result["rankings"]["image"]["screened"], 2)
