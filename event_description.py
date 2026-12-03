"""Describe stored CN-CLIP evidence using fixed FP16-model anchors and motion measurements."""

from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from clip_backend import MODEL_ID
from clip_runtime.profiles import A16W8_MODEL_IDS
from clip_runtime.semantic_assets import banks_for

VERSION = 1
ROOT = Path(__file__).resolve().parent
ASSET = ROOT / "clip_runtime" / "description_anchors.npz"
ASSET_SHA256 = "727a86493197607e607cf3f263262e54ec107955f811273f90578c7db73b6e17"


@lru_cache(maxsize=4)
def load_anchors(model_id, directory):
    """The packaged bank was exported on the board after hashing both NB files and vocab."""
    if model_id != MODEL_ID:
        return None
    try:
        manifest = {
            line.split()[1].lstrip("*"): line.split()[0]
            for line in (Path(directory) / "CNCLIP.sha256").read_text().splitlines()
        }
        if hashlib.sha256(ASSET.read_bytes()).hexdigest() != ASSET_SHA256:
            return None
        with np.load(ASSET, allow_pickle=False) as bank:
            if (
                bank["model_id"].item() != model_id
                or json.loads(bank["hashes"].item()) != manifest
            ):
                return None
            return bank["keys"].tolist(), bank["vectors"]
    except (OSError, KeyError, ValueError, IndexError):
        return None


def anchors_for(clip):
    raw = getattr(clip, "raw", clip)
    if getattr(raw, "model_id", None) in A16W8_MODEL_IDS:
        return banks_for(raw)["description"]
    return load_anchors(
        getattr(raw, "model_id", None),
        str(getattr(raw, "model_dir", None) or os.environ.get("CLIP_MODEL_DIR", ROOT / "models")),
    )


def _activity_region(frames):
    # Source motion bounds are preferable. Older events sometimes only have the
    # padded motion ROI. A box spanning most of the view cannot localize activity.
    zones = []
    for frame in frames:
        box = frame.get("keyframe", {}).get("motion_box") or frame.get("roi_box")
        if not box or len(box) != 4:
            continue
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1) or x1 - x0 > 0.70:
            continue
        cx = (x0 + x1) / 2
        zones.append("左侧" if cx < 0.39 else "右侧" if cx > 0.61 else "中部")
    if zones:
        zone = max(zones, key=zones.count)
        if zones.count(zone) > len(frames) / 2 and zones.count(zone) > len(zones) / 2:
            return zone
    return None


def _labels(rows, anchors):
    if anchors is None or len(rows) < 2:
        return []
    names, bank = anchors
    try:
        features = np.stack(
            [
                np.frombuffer(row[1], dtype="<f4")
                if isinstance(row[1], bytes)
                else np.asarray(row[1], dtype=np.float32)
                for row in rows
            ]
        )
    except (ValueError, TypeError):
        return []
    if features.shape != (len(rows), 512) or not np.isfinite(features).all():
        return []
    # Direct reduction avoids multithreaded BLAS scheduling for a 1–3 frame event.
    scores = dict(zip(names, np.einsum("ij,kj->ki", features, bank, optimize=False)))
    person = np.maximum(scores["person"], scores["person2"])
    empty = np.maximum(scores["empty"], scores["empty2"])
    person_margin = person - empty
    people = (person >= 0.138) & (person_margin >= 0.025)
    motion = np.array([row[2] for row in rows])
    region = rows[0][3]
    labels = []

    def keep(key, text, values, margins, mask):
        support = int(np.count_nonzero(mask))
        offsets = [r[0] for r, yes in zip(rows, mask) if yes]
        if (
            support >= 2
            and support * 2 >= len(rows)
            and offsets[-1] - offsets[0] >= 0.9
        ):
            labels.append(
                dict(
                    id=key,
                    label=text,
                    score=round(float(np.mean(values[mask])), 4),
                    margin=round(float(np.mean(margins[mask])), 4),
                    support=support,
                    region=region,
                )
            )
            return True
        return False

    if keep("person", "人物", person, person_margin, people):
        colors = {
            "dark": ("深色上衣", np.maximum(scores["dark"], scores["black"])),
            "light": ("浅色上衣", np.maximum(scores["light"], scores["white"])),
            **{
                k: (v, scores[k])
                for k, v in (
                    ("blue", "蓝色上衣"),
                    ("red", "红色上衣"),
                    ("green", "绿色上衣"),
                    ("yellow", "黄色上衣"),
                    ("camo", "迷彩服"),
                )
            },
        }
        for key, (label, values) in colors.items():
            alternative = np.maximum.reduce(
                [s for k, (_, s) in colors.items() if k != key]
            )
            gap = values - alternative
            # Avoid inferring clothes from distant motion or background coloration.
            enough = values >= (0.11 if key in ("light", "dark") else 0.16)
            # Light clothing includes light chromatic tones. Also require a lead over dark clothing.
            gap_ok = (
                ((gap >= 0.004) & (values - colors["dark"][1] >= 0.018))
                if key == "light"
                else gap >= 0.022
            )
            if keep(
                key, label, values, gap, people & (motion >= 0.025) & enough & gap_ok
            ):
                break

    # Score related prompts on the same view; compare against common indoor
    # backgrounds. An object cue alone cannot establish ownership or an action.
    box = scores["box"]
    box_gap = box - np.maximum(empty, scores["desk"])
    keep(
        "box",
        "纸箱",
        box,
        box_gap,
        (box >= 0.235)
        & (box_gap >= 0.045)
        & ((scores["holding"] >= 0.19) | (scores["box2"] >= 0.18)),
    )
    for key, label in (("chair", "椅子"), ("car", "汽车"), ("bike", "自行车")):
        value = np.minimum(scores[key], scores[key + "2"])
        gap = value - np.maximum.reduce([empty, scores["desk"], scores["box"]])
        keep(key, label, value, gap, (value >= 0.24) & (gap >= 0.035))
    return labels


def describe(evidence, anchors):
    # Avoid counting a historical full frame and its derived ROI as two observations.
    frames = sorted(
        {float(f["offset"]): f for f in evidence}.values(), key=lambda f: f["offset"]
    )
    by_region = {"frame": [], "motion_roi": []}
    motions = []
    for f in frames:
        scores = f.get("scores") or {}
        motion = scores.get("motion")
        if (
            motion is not None
            and math.isfinite(float(motion))
            and 0 <= float(motion) <= 1
        ):
            motion = float(motion)
            motions.append(motion)
        else:
            motion = 0.0
        vec, region = (
            f.get("vector"),
            "motion_roi" if f.get("model_crop") is not None else "frame",
        )
        if f.get("roi_vector") is not None and scores.get("source") == "motion_roi":
            vec, region = f["roi_vector"], "motion_roi"
        if vec is not None:
            by_region[region].append((f["offset"], vec, motion, region))
    strong = []
    for rows in by_region.values():
        found = _labels(rows, anchors)
        if len(found) > len(strong):
            strong = found
    n = len(frames)
    span = round(float(frames[-1]["offset"] - frames[0]["offset"]), 2) if n else 0.0
    peak = max(motions, default=None)
    region = _activity_region(frames)
    subjects = []
    ids = {x["id"] for x in strong}
    if "person" in ids:
        garment = next(
            (
                x["label"]
                for x in strong
                if x["id"]
                in {"dark", "light", "blue", "red", "green", "yellow", "camo"}
            ),
            None,
        )
        subjects.append(("穿" + garment + "的人") if garment else "人影")
    subjects.extend(
        x["label"] for x in strong if x["id"] in {"box", "chair", "car", "bike"}
    )
    lead = "多帧画面疑似出现" + "和".join(subjects) + "。" if subjects else ""
    location = ("检测到的变化位于画面" + region + "。") if region else ""
    duration = (
        f"{n} 张证据图的首尾间隔为 {span:g} 秒" if n > 1 else f"保存了 {n} 张证据图"
    )
    fraction = f"，变化像素最多占画面的 {100 * peak:.1f}%" if peak is not None else ""
    text = f"{lead}{location}{duration}{fraction}。"
    return dict(
        description=text,
        description_evidence=dict(
            version=VERSION,
            method="stored_cnclip_anchors" if strong else "motion_measurements",
            observations=n,
            span_seconds=span,
            motion_peak=round(peak, 5) if peak is not None else None,
            activity_region=region,
            labels=strong,
        ),
    )
