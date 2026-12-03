import ctypes as C
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from clip_backend import image_tensor
from clip_runtime.profiles import A16W8, FP16, identify
from clip_runtime.semantic_assets import build, banks_for, DESCRIPTION, PROMPTS
from clip_runtime.ta_runtime import Network, TensorAttr
from clip_runtime.tokenizer import Tokenizer


class ClipProfileTests(unittest.TestCase):
    def test_no_cross_pair_or_forged_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            rows = A16W8.hashes
            (p / "CNCLIP.sha256").write_text("".join(f"{v}  {k}\n" for k, v in rows.items()))
            self.assertEqual(identify(p, verify_files=False), A16W8)
            (p / A16W8.image_name).write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "校验"):
                identify(p)
            (p / "CNCLIP.sha256").write_text(
                (p / "CNCLIP.sha256").read_text().replace(A16W8.text_sha256, FP16.text_sha256))
            with self.assertRaisesRegex(ValueError, "组合"):
                identify(p, verify_files=False)

    def test_a16w8_preprocessing_ties_padding_and_saturation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.png"
            # 224 * 129 / 448 = 64.5, rounds to even (64). Rows 80..143 form the subject.
            Image.new("RGB", (448, 129), (255, 0, 255)).save(path)
            x = image_tensor(path, A16W8)
            self.assertEqual((x.dtype, x.shape), (np.int16, (1, 3, 224, 224)))
            self.assertEqual(np.nonzero(x[0,2,:,120] == 32767)[0].tolist(), list(range(80,144)))
            ref = (np.array([255,0,255], dtype=np.float32)/255 - [.48145466,.45782750,.40821073]) / [.26862954,.26130258,.27577711]
            np.testing.assert_array_equal(x[0,:,100,120], np.clip(np.rint(ref/A16W8.image_scale), -32768, 32767))

    def test_affine_query_checks_scale_and_zero(self):
        net = Network.__new__(Network)
        net.ctx = C.c_uint64(1)
        net.api = Mock()
        def fill(ctx, query, pointer):
            attr = C.cast(pointer, C.POINTER(TensorAttr)).contents
            attr.dtype = 5
            attr.dim_count = 4
            attr.dims[:4] = [224,224,3,1]
            attr.quant = 2
            attr.quant_data[0] = np.float32(A16W8.image_scale).view(np.uint32).item()
            attr.quant_data[1] = self.zero
            return 0
        net.api.ta_runtime_query.side_effect = fill
        self.zero = 0
        net._verify_attr(2, (224,224,3,1), 5, A16W8.image_scale)
        self.zero = 1
        with self.assertRaisesRegex(RuntimeError, "zero point"):
            net._verify_attr(2, (224,224,3,1), 5, A16W8.image_scale)

    def test_new_tokenizer_truncates_and_old_rules_remain(self):
        with tempfile.TemporaryDirectory() as tmp:
            vocab = Path(tmp) / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n猫\n")
            tok = Tokenizer(vocab, truncate=True)
            self.assertEqual(tok.encode("猫"*60), [2] + [4]*50 + [3])
            self.assertEqual(tok.encode(""), [2,3] + [0]*50)
            with self.assertRaises(ValueError):
                Tokenizer(vocab).encode("猫"*60)

    def test_version_specific_assets_are_atomically_preserved_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip = Mock(model_id=A16W8.model_id, backend="ea6530-npu", assets_dir=root / "assets")
            clip.profile = A16W8
            clip.raw = clip
            clip.text.side_effect = (v for v in np.eye(512, dtype=np.float32)[:len(PROMPTS)])
            path = build(clip)
            original = path.read_bytes()
            self.assertEqual(clip.text.call_count, len(PROMPTS))
            banks = banks_for(clip)
            self.assertEqual(banks["description"][0], [key for key, _ in DESCRIPTION])
            self.assertEqual(banks["parcel"].shape, (6,512))
            self.assertEqual(banks["bag"].shape, (4,512))
            clip.text.side_effect = lambda prompt: np.zeros(512, np.float32)
            with self.assertRaises(ValueError):
                build(clip)
            self.assertEqual(path.read_bytes(), original)
