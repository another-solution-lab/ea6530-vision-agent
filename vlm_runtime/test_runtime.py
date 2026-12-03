import io
import hashlib
import json
import socket
import tempfile
import time
import zipfile
from pathlib import Path
from unittest import TestCase, main
from PIL import Image
from .contract import plain, render
from .runner import VisualRunner, tile
from unittest.mock import Mock, patch


class RuntimeContracts(TestCase):
    def test_single_variant_archive_verification_retries_without_partial_output(self):
        from .stage_models import FILES, WEIGHTS, stage
        model_bytes = b"fixture model"
        model_hash = hashlib.sha256(model_bytes).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(WEIGHTS, {"fixture": model_hash}):
            root = Path(tmp)
            archive = root / "example.zip"
            dest = root / "models"
            for valid in (False, True):
                with zipfile.ZipFile(archive, "w") as z:
                    sums = []
                    for name in FILES:
                        payload = model_bytes if name.endswith(".alm") else name.encode()
                        sums.append(f"{hashlib.sha256(payload).hexdigest()}  board/{name}")
                        if not valid and name == "tokenizer.json":
                            payload = b"wrong bytes"
                        z.writestr("release/board/" + name, payload)
                    z.writestr("release/SHA256SUMS", "\n".join(sums))
                if not valid:
                    with self.assertRaisesRegex(ValueError, "tokenizer.json"):
                        stage([archive], dest)
                    self.assertEqual(list(dest.iterdir()), [])
                else:
                    stage([archive], dest)
            manifest = json.loads((dest / "manifest.json").read_text())
            self.assertEqual(set(manifest), {"fixture"})
            self.assertEqual({f["filename"] for f in manifest["fixture"]}, set(FILES))
            self.assertEqual((dest / "fixture/internvl_chat_strip.alm").read_bytes(), model_bytes)

    def test_release_identity_distinguishes_fp16_from_a16w8(self):
        from .contract import PROFILES
        from .stage_models import WEIGHTS
        from tools.select_internvl import verify
        profiles = {v[0]: v[1:] for v in PROFILES.values()}
        self.assertEqual(profiles["flash64-a16w8"], (64, 1760100352))
        self.assertNotEqual(profiles["flash64-a16w8"], profiles["flash64"])
        self.assertNotEqual(WEIGHTS["flash64-a16w8"], WEIGHTS["flash64"])
        with patch("tools.select_internvl.check_profile", return_value=("flash64", 64)):
            with self.assertRaisesRegex(ValueError, "期望 flash64-a16w8"):
                verify(Path("fixture"), expected_variant="flash64-a16w8")

    def test_only_agent_and_arbitrary_image_call_are_exposed_to_business(self):
        model = VisualRunner()
        self.assertFalse(
            any(
                hasattr(model, key)
                for key in ("run", "_describe_person", "_attributes", "_refs")
            )
        )
        raw = io.BytesIO()
        Image.new("RGB", (30, 15)).save(raw, "PNG")
        with patch.object(
            model, "_call", side_effect=[{"answer": "甲"}, {"answer": "好"}]
        ) as ask:
            self.assertEqual(
                model.ask(raw.getvalue(), "哪个候选更接近查询？")["answer"], "甲"
            )
            self.assertEqual(model.text("只回答好。")["answer"], "好")
        self.assertEqual(ask.call_count, 2)

    def test_retired_jsonl_commands_do_not_open_a_model(self):
        from . import __main__ as cli

        with (
            patch("sys.argv", ["vlm_runtime", "--session"]),
            patch(
                "sys.stdin",
                io.StringIO('{"kind":"alert","query":"包","image":"camera.jpg"}\n'),
            ),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch.object(cli, "VisualRunner") as constructor,
        ):
            cli.main()
        self.assertIn("仅支持 agent 或 ask", stdout.getvalue())
        constructor.return_value.ask.assert_not_called()
        constructor.return_value.text.assert_not_called()

    def test_visual_span(self):
        for count in (64, 256):
            prompt = render("有包装箱吗", count)
            self.assertEqual(prompt.count("<IMG_CONTEXT>"), count)
            self.assertIn(
                "<img>" + "<IMG_CONTEXT>" * count + "</img>\n有包装箱吗", prompt
            )
        with self.assertRaises(ValueError):
            plain("查询<|im_start|>")

    def test_holding_query_preserves_other_requirements(self):
        from .attributes import holding_query

        for text in (
            "拿箱子的人",
            "手里拿着包装箱的人",
            "找一下有人抱纸箱",
            "同一个人手中拿着或怀里抱着箱状包裹",
            "手持纸箱的人",
        ):
            self.assertTrue(holding_query(text), text)
        for text in (
            "门口地上有纸箱",
            "送货员刚刚送达",
            "穿黄衣来拿箱子的人",
            "没拿纸箱",
            "两个人搬箱子",
            "拿箱子走出门的人",
            "怀里的方形电器",
        ):
            self.assertFalse(holding_query(text), text)

    def test_runtime_residency_tracks_process_lifetime(self):
        runner = VisualRunner()
        self.assertFalse(runner.is_loaded)
        proc = Mock()
        proc.poll.return_value = None
        runner._process = proc
        self.assertTrue(runner.is_loaded)
        proc.poll.return_value = 1
        self.assertFalse(runner.is_loaded)
        runner.close()
        self.assertFalse(runner.is_loaded)

    def test_call_records_process_bound_to_answer_socket(self):
        runner = VisualRunner()
        runner._process = Mock(pid=2048)
        left, right = socket.socketpair()
        with left, right, patch.object(runner, "_start", return_value=left):
            right.sendall(b'{"answer":"yes","cold_request":false,"load_ms":0}\n')
            out = runner._call("photo", "question", lambda: False, time.monotonic() + 1)
        self.assertEqual(out["native_pid"], 2048)
        self.assertTrue(out["executed"])
        self.assertFalse(out["cold_request"])

    def test_resident_lease_refuses_cold_reload_and_engine_mode_change(self):
        runner = VisualRunner()
        with patch("vlm_runtime.runner.subprocess.Popen") as start:
            with runner.resident_image() as ready:
                self.assertFalse(ready)
            child = Mock()
            child.poll.return_value = None
            runner._process, runner._mode, runner._sock = child, "image", object()
            with runner.resident_image() as ready:
                self.assertTrue(ready)
                self.assertIs(runner._start("image"), runner._sock)
                with self.assertRaisesRegex(RuntimeError, "常驻"):
                    runner._start("text")
                child.poll.return_value = 1
                with self.assertRaisesRegex(RuntimeError, "常驻"):
                    runner._start("image")
            self.assertIsNone(runner._leased_process)
            start.assert_not_called()

    def test_square_tile_proportions_and_unique_paths(self):
        small = Image.new("RGB", (20, 10), "red")
        buf = io.BytesIO()
        small.save(buf, "PNG")
        with tile(buf.getvalue()) as first, tile(buf.getvalue()) as second:
            self.assertNotEqual(first, second)
            with Image.open(first) as result:
                self.assertEqual(result.size, (448, 448))
                self.assertEqual(result.getpixel((0, 224)), (255, 0, 0))
                self.assertNotEqual(result.getpixel((0, 0)), (255, 0, 0))
        self.assertFalse(Path(first).exists())


if __name__ == "__main__":
    main()
