"""Best-Shot frame quality scoring (sharpness + target completeness) for multi-frame events.

Replaces v0's max(motion) keyframe selection, which picked the blurriest frame in 64.5% of
real RTSP events during Phase 1 auditing.
"""
import io
import math
from pathlib import Path

import numpy as np
from PIL import Image


def frame_sharpness(image_source) -> float:
    """Compute fast Laplacian variance sharpness score on a normalized 480x270 luma plane."""
    if isinstance(image_source, (bytes, bytearray, memoryview)):
        opener = io.BytesIO(image_source)
    else:
        opener = Path(image_source)
    with Image.open(opener) as im:
        gray = np.asarray(im.convert("L").resize((480, 270), Image.Resampling.BILINEAR), dtype=np.float32)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    val = float(np.var(lap))
    return val if math.isfinite(val) else 0.0


laplacian_sharpness = frame_sharpness


def target_completeness(dets, width, height) -> float:
    """Score how complete, well-framed, and confident detected commercial targets are."""
    if not dets or width <= 0 or height <= 0:
        return 0.0
    best = 0.0
    for d in dets:
        x0, y0, x1, y1 = d["bbox"]
        area = max(0.0, (x1 - x0) * (y1 - y0)) / float(width * height)
        # Penalize heavily clipped boxes hugging frame borders
        border_hits = int(x0 <= 2) + int(y0 <= 2) + int(x1 >= width - 2) + int(y1 >= height - 2)
        border_factor = max(0.55, 1.0 - 0.12 * border_hits)
        # Prefer salient targets (saturate around 18% area) weighted by confidence
        size_factor = min(1.0, math.sqrt(area / 0.06))
        s = float(d["score"]) * (0.45 + 0.55 * size_factor) * border_factor
        if s > best:
            best = s
    return best


def select_best_shot(frames, detector=None, conf_thresh=0.22):
    """Select the sharpest, most complete frame from a list of frame paths/bytes.

    Returns (best_index, best_sharpness, per_frame_metrics).
    """
    if not frames:
        return 0, 0.0, []
    if len(frames) == 1:
        sh = frame_sharpness(frames[0])
        return 0, sh, [{"index": 0, "sharpness": round(sh, 2), "completeness": 0.0, "score": round(sh, 2)}]

    sharpness_vals = [frame_sharpness(f) for f in frames]
    max_sh = max(sharpness_vals) or 1.0
    metrics = []
    best_idx = 0
    best_score = -1.0
    for idx, (frame, sh) in enumerate(zip(frames, sharpness_vals)):
        comp = 0.0
        if detector is not None:
            try:
                dets, w, h = detector.detect(frame, conf_thresh=conf_thresh, commercial_only=True)
                comp = target_completeness(dets, w, h)
            except Exception:
                comp = 0.0
        norm_sh = sh / max_sh
        # Sharpness dominates (0.60) while target completeness prevents picking an empty sharp frame (0.40)
        combined = (0.60 * norm_sh + 0.40 * comp) if detector is not None else norm_sh
        metrics.append({
            "index": idx,
            "sharpness": round(sh, 2),
            "completeness": round(comp, 4),
            "score": round(combined, 4),
        })
        if combined > best_score:
            best_score = combined
            best_idx = idx
    return best_idx, sharpness_vals[best_idx], metrics
