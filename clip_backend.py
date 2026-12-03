"""Persistent CN-CLIP image/text encoders for the EA6530 and desktop demo."""
import os
import platform
import threading
import weakref
from pathlib import Path

import numpy as np

from clip_runtime.profiles import A16W8, FP16, identify
from clip_runtime.tokenizer import Tokenizer


ROOT = Path(__file__).resolve().parent
ROUND3_EXPORT = ROOT.parent / "benchmarks" / "cnclip-round3-s11-2-20261124" / "export"
MODEL_ID = FP16.model_id
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def image_tensor(path, profile=FP16):
    try:
        import cv2
    except ImportError:
        cv2 = None
    if cv2 is None:
        from clip_runtime.image_io import cubic_resize, load_rgb
        image = load_rgb(path)
    else:
        image = cv2.imread(os.fspath(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法解码图片 {path}")
    height, width = image.shape[:2]
    if profile.is_a16w8:
        scale = 224 / max(height, width)
        new_w, new_h = [max(1, round(v * scale)) for v in (width, height)]
    else:
        scale = np.float32(224) / np.float32(max(height, width))
        new_w, new_h = [max(1, int(np.floor(np.float32(v) * scale + 0.5)))
                        for v in (width, height)]
    if cv2 is None:
        resized = cubic_resize(image, new_w, new_h)
    else:
        thumb = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        resized = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
    left, top = (224 - new_w) // 2, (224 - new_h) // 2
    rgb = np.full((224, 224, 3), 114, dtype=np.uint8)
    rgb[top:top + new_h, left:left + new_w] = resized
    if profile.is_a16w8:
        scaled = (rgb.astype(np.float32) / np.float32(255) - MEAN) / STD
        scaled = np.clip(np.rint(scaled / np.float32(profile.image_scale)), -32768, 32767).astype(np.int16)
    else:
        scaled = (rgb.astype(np.float32) * np.float32(1.0 / 255.0) - MEAN) / STD
    return np.ascontiguousarray(scaled.transpose(2, 0, 1)[None])


class OnnxSession:
    def __init__(self, path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def run(self, value):
        return self.session.run(None, {self.input_name: value})[0]


class ClipBackend:
    """Serializes model calls and returns independent, unit-normalized 512D FP32 vectors."""
    model_id = MODEL_ID

    def __init__(self, backend=None, model_dir=None, onnx_dir=None):
        backend = backend or os.environ.get("CLIP_BACKEND", "auto")
        if backend == "auto":
            backend = "ea6530-npu" if platform.machine() == "riscv64" else "onnx-cpu"
        self.backend = self.name = backend
        self._lock = threading.RLock()
        self._closed = False
        self._image_ready = threading.Event()
        self._text_ready = threading.Event()
        models = Path(model_dir or os.environ.get("CLIP_MODEL_DIR", ROOT / "models"))
        self.model_dir = models.resolve()
        self.profile = identify(self.model_dir, verify_files=(backend == "ea6530-npu"))
        self.model_id = self.profile.model_id
        self.assets_dir = self.profile.assets_dir(self.model_dir)
        if backend == "onnx-cpu" and self.profile.is_a16w8:
            raise ValueError("A16W8 索引需使用板端量化双塔，不能与桌面浮点向量混用")
        self.tokenizer = Tokenizer(self.model_dir / "vocab.txt", truncate=self.profile.is_a16w8)
        self._release = None
        self.preprocess = lambda path: image_tensor(path, self.profile)
        if backend == "ea6530-npu":
            from clip_runtime.ta_runtime import TaRuntime
            from clip_runtime.native_image import NativeImage
            try:
                self.preprocess = NativeImage(MEAN, STD, self.profile)
            except (OSError, AttributeError):
                pass  # Use the matched NumPy/Pillow path on boards without the native helper.
            runtime = TaRuntime(self.model_dir, self.profile)
            self._release = weakref.finalize(self, runtime.close)
            self._image = runtime.image
            self._text = runtime.text
        elif backend == "onnx-cpu":
            exports = Path(onnx_dir or os.environ.get("CLIP_ONNX_DIR", ROUND3_EXPORT))
            self._image = OnnxSession(exports / "round3_image.onnx")
            self._text = OnnxSession(exports / "round3_text.onnx")
        else:
            raise ValueError(f"未知 CLIP 后端 {backend}")

    def _encode(self, session, value):
        if self._closed:
            raise RuntimeError("CN-CLIP backend has closed")
        feature = np.asarray(session.run(value), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(feature.astype(np.float64)))
        if feature.size != 512 or not np.isfinite(norm) or norm < 1e-12:
            raise RuntimeError("CN-CLIP 输出不是有效的 512 维向量")
        normalized = feature / np.float32(norm)
        ready = self._image_ready if session is self._image else self._text_ready
        if not ready.is_set():
            ready.set()
        return normalized

    def encoder_readiness(self):
        """A model is ready only after a real call returns a valid 512D embedding."""
        return {"image_ready": self._image_ready.is_set(), "text_ready": self._text_ready.is_set()}

    def image(self, path):
        value = self.preprocess(path)
        with self._lock:
            return self._encode(self._image, value)

    def text(self, text):
        tokens = np.array([self.tokenizer.encode(text)], dtype=np.int64)
        with self._lock:
            return self._encode(self._text, tokens)

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._image_ready.clear()
                self._text_ready.clear()
                if self._release is not None:
                    self._release()
                self._image = self._text = None
