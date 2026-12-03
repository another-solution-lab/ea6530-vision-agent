"""Per-camera temporal CN-CLIP detection for visual task plans and legacy parcel alerts."""

from collections import deque
import io
import math
import os
from pathlib import Path
import threading

import numpy as np
from PIL import Image, ImageChops

from clip_backend import MEAN, STD
from task_plan import validate_plan

_PROMPT_LOCK = threading.Lock()


PROMPTS = {
    "holding": "有人手里拿着纸箱",
    "carrying": "一个人双手抱着纸箱走过来",
    "person": "画面中有一个人",
    "ground": "门口地上放着一个纸箱",
    "empty_handed": "一个人空手走路",
}


def image_vector(clip, image):
    """Prefer existing paths, or use RAM for uploaded/cropped JPEGs."""
    if not isinstance(image, (bytes, bytearray, memoryview)):
        return np.asarray(clip.image(image), dtype="<f4")
    if hasattr(clip, "image_bytes"):
        return np.asarray(clip.image_bytes(bytes(image)), dtype="<f4")
    if hasattr(os, "memfd_create"):
        fd = os.memfd_create("event-query.jpg")
        try:
            with os.fdopen(os.dup(fd), "wb") as target:
                target.write(image)
            return np.asarray(clip.image(f"/proc/self/fd/{fd}"), dtype="<f4")
        finally:
            os.close(fd)
    if hasattr(clip, "raw") and hasattr(clip, "lock"):
        with clip.lock:
            return image_vector(clip.raw, image)
    # Desktop ONNX accepts the same RGB letterbox tensor without a temporary file.
    import cv2

    decoded = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("无法解码图片")
    h, w = decoded.shape[:2]
    scale = np.float32(224 / max(h, w))
    tw, th = (max(1, int(np.floor(np.float32(v) * scale + 0.5))) for v in (w, h))
    small = cv2.resize(decoded, (tw, th), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
    rgb = np.full((224, 224, 3), 114, dtype=np.uint8)
    left, top = (224 - tw) // 2, (224 - th) // 2
    rgb[top : top + th, left : left + tw] = small
    values = (rgb.astype(np.float32) * np.float32(1 / 255) - MEAN) / STD
    tensor = np.ascontiguousarray(values.transpose(2, 0, 1)[None])
    with clip._lock:
        return np.asarray(clip._encode(clip._image, tensor), dtype="<f4")


def _motion_crop(jpeg, box):
    if box is None or len(box) != 4:
        return None, None
    x0, y0, x1, y1 = map(float, box)
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        return None, None
    width, height = x1 - x0, y1 - y0
    if not 0.0006 <= width * height < 0.70:
        return None, None
    # Include context for hands and carton, and clip against the view boundaries.
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = max(0.12, width * 1.55) / 2, max(0.22, height * 1.55) / 2
    bounds = (max(0, cx - dx), max(0, cy - dy), min(1, cx + dx), min(1, cy + dy))
    return _crop_jpeg(jpeg, bounds)


def _crop_jpeg(jpeg, bounds):
    with Image.open(io.BytesIO(jpeg)) as frame:
        w, h = frame.size
        x0, y0, x1, y1 = bounds
        pixels = (int(x0 * w), int(y0 * h), math.ceil(x1 * w), math.ceil(y1 * h))
        if pixels == (0, 0, w, h):
            return None, None
        crop = frame.crop(pixels)
        out = io.BytesIO()
        crop.save(out, format="JPEG", quality=92)
    return out.getvalue(), [v / s for v, s in zip(pixels, (w, h, w, h))]


def encode_observation(clip, jpeg, info, *, allow_crop):
    crop, box = (
        _motion_crop(jpeg, info.get("motion_box")) if allow_crop else (None, None)
    )
    vector = image_vector(clip, crop if crop is not None else jpeg)
    return dict(
        offset=float(info["offset"]),
        timestamp=float(info["timestamp"]),
        jpeg=jpeg,
        vector=vector,
        model_crop=crop,
        roi_box=box,
        scores=dict(
            source="motion_roi" if crop is not None else "frame",
            motion=float(info["motion"]),
        ),
        keyframe={
            k: v for k, v in info.items() if k not in ("jpeg", "vector", "roi_vector")
        },
    )


class EventDetector:
    """Cache prompt embeddings once per shared backend; keep evidence only in RAM."""

    def __init__(
        self,
        clip,
        *,
        task_plan=None,
        min_score=None,
        min_margin=None,
        min_motion=None,
        min_span=None,
        max_gap=None,
        cooldown=None,
    ):
        self.clip = clip
        self.task_plan = validate_plan(task_plan) if task_plan is not None else None
        if self.task_plan is not None:
            self.prompts = np.stack([clip.text(self.task_plan[key]) for key in ("condition", "negative_condition")])
            prefix = "EVENT_SEMANTIC_"
        else:
            with _PROMPT_LOCK:
                if not hasattr(clip, "_carton_prompt_vectors"):
                    clip._carton_prompt_vectors = np.stack(
                        [clip.text(prompt) for prompt in PROMPTS.values()]
                    )
            self.prompts = clip._carton_prompt_vectors
            prefix = "EVENT_CARRY_"
        self.min_score = float(min_score if min_score is not None else os.getenv(prefix + "SCORE", ".20"))
        self.min_margin = float(min_margin if min_margin is not None else os.getenv(prefix + "MARGIN", ".015"))
        self.min_motion = float(
            min_motion
            if min_motion is not None
            else (0 if self.task_plan is not None else os.getenv("EVENT_CARRY_MOTION", ".002"))
        )
        self.min_span = float(
            min_span
            if min_span is not None
            else os.getenv("EVENT_CARRY_MIN_SPAN", "1.0")
        )
        self.max_gap = float(
            max_gap if max_gap is not None else os.getenv("EVENT_CARRY_MAX_GAP", "2.1")
        )
        self.cooldown = float(
            cooldown if cooldown is not None else os.getenv("EVENT_CARRY_COOLDOWN", "5")
        )
        if not all(
            math.isfinite(v)
            for v in (
                self.min_score,
                self.min_margin,
                self.min_motion,
                self.min_span,
                self.max_gap,
                self.cooldown,
            )
        ):
            raise ValueError("事件阈值须为有限数值")
        self.window = deque(maxlen=16)
        self.last_hit = -math.inf
        self.absent_since = None
        self.last_offset = None
        self.last_encoded_offset = None
        self.active = False
        self.previous_gray = None

    def _scores(self, vector):
        cosines = self.prompts @ vector
        if self.task_plan is not None:
            positive, counter = map(float, cosines)
            return dict(positive=positive, counter=counter, margin=positive - counter)
        d = dict(zip(PROMPTS, map(float, cosines)))
        positive = max(d["holding"], d["carrying"])
        counter = max(d["ground"], d["empty_handed"])
        d.update(positive=positive, counter=counter, margin=positive - counter)
        return d

    def observe(self, image, info, *, prepared=None):
        offset, stamp = float(info["offset"]), float(info["timestamp"])
        if not math.isfinite(offset) or not math.isfinite(stamp):
            raise ValueError("无效的采集时间")
        if self.last_offset is not None and offset <= self.last_offset:
            return {
                "status": "tracking" if self.window else "idle",
                "event": None,
                "scores": {},
            }
        if self.last_offset is not None and offset - self.last_offset > self.max_gap:
            self.absent_since = None
        self.last_offset = offset
        if self.window and offset - self.window[-1]["offset"] > self.max_gap:
            self.window.clear()
        if self.task_plan is None and self.active and offset - self.last_hit > self.cooldown:
            self.active = False
        if (
            "motion" in info
            and "motion_box" in info
            and float(info["motion"]) < self.min_motion
        ):
            result = self._emit()
            result["scores"] = {
                "source": "motion_gate",
                "motion": float(info["motion"]),
            }
            return result
        if (
            self.last_encoded_offset is not None
            and offset - self.last_encoded_offset < 1.0 - 1e-8
        ):
            result = self._emit()
            result["scores"] = {"source": "source_rate_gate"}
            return result
        if isinstance(image, (bytes, bytearray, memoryview)):
            jpeg = bytes(image)
        else:
            jpeg = info.get("jpeg") or Path(image).read_bytes()
        motion = float(info.get("motion", 0.0))
        box = info.get("motion_box")
        if "motion" not in info:
            with Image.open(io.BytesIO(jpeg)) as frame:
                gray = frame.convert("L").resize((96, 54), Image.Resampling.BOX)
            if self.previous_gray is not None:
                delta = ImageChops.difference(gray, self.previous_gray).point(
                    [0] * 22 + [255] * 234
                )
                motion = delta.histogram()[255] / (96 * 54)
                bounds = delta.getbbox()
                if bounds:
                    box = [v / s for v, s in zip(bounds, (96, 54, 96, 54))]
            self.previous_gray = gray
        if motion < self.min_motion:
            result = self._emit()
            result["scores"] = {"source": "motion_gate", "motion": motion}
            return result
        # Select the region before the one permitted image encoding.
        self.last_encoded_offset = offset
        observed = (
            prepared
            if prepared is not None
            else encode_observation(
                self.clip,
                jpeg,
                dict(info, motion=motion, motion_box=box),
                allow_crop=self.task_plan is None,
            )
        )
        crop = observed["model_crop"]
        matches = self._scores(observed["vector"])
        valid = (
            matches["positive"] >= self.min_score
            and matches["margin"] >= self.min_margin
        )
        scores = dict(
            full=matches if crop is None else None,
            roi=matches if crop is not None else None,
            source="motion_roi" if crop is not None else "frame",
            positive=matches["positive"],
            margin=matches["margin"],
            motion=motion,
        )
        if self.task_plan is not None:
            scores["counter"] = matches["counter"]
            if valid:
                self.absent_since = None
            else:
                self.window.clear()
                if self.absent_since is None:
                    self.absent_since = offset
                # Missing samples do not prove that a continuously visible state ended.
                if offset - self.absent_since >= self.cooldown:
                    self.active = False
        observed["scores"] = scores
        if valid and motion >= self.min_motion:
            self.last_hit = offset
            if self.active:
                return {"status": "cooldown", "event": None, "scores": scores}
            self.window.append(observed)
        result = self._emit()
        result["scores"] = scores
        return result

    def _emit(self):
        if (
            len(self.window) < 2
            or self.window[-1]["offset"] - self.window[0]["offset"] < self.min_span
        ):
            return {
                "status": (
                    "cooldown" if self.active else "tracking" if self.window else "idle"
                ),
                "event": None,
                "scores": {},
            }
        first, last = self.window[0], self.window[-1]
        peak = max(self.window, key=lambda row: row["scores"]["margin"])
        evidence = {r["offset"]: r for r in (first, peak, last)}
        event = dict(
            start=first["timestamp"],
            end=last["timestamp"],
            peak=peak["timestamp"],
            start_offset=first["offset"],
            end_offset=last["offset"],
            peak_offset=peak["offset"],
            evidence=[evidence[o] for o in sorted(evidence)],
            keyframe=peak["keyframe"],
            state="pending",
            reason="多个独立秒级画面同时满足运动、抱箱语义及反证差值阈值",
            scores=dict(
                positive=peak["scores"]["positive"], margin=peak["scores"]["margin"]
            ),
            thresholds=dict(
                min_score=self.min_score,
                min_margin=self.min_margin,
                min_motion=self.min_motion,
                min_span=self.min_span,
                max_gap=self.max_gap,
            ),
        )
        if self.task_plan is not None:
            event["reason"] = f"多个独立采样画面满足“{self.task_plan['condition']}”的相似度及正反例分差阈值"
            event["scores"]["counter"] = peak["scores"]["counter"]
        self.window.clear()
        self.active = True
        return {"status": "candidate", "event": event, "scores": {}}

    def reset(self):
        self.window.clear()
        self.active = False
        self.last_hit = -math.inf
        self.absent_since = None
        self.last_offset = None
        self.last_encoded_offset = None
        self.previous_gray = None

    def flush(self):
        result = self._emit()
        self.reset()
        return result
