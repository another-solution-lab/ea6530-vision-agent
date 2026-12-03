"""Choose which evidence JPEG gets reviewed next. CLIP ranks and verdicts stay separate."""

import re
import sqlite3
from collections import defaultdict

from vlm_runtime.attributes import predicate, target_fields


PROTECTED = 12
MAX_CANDIDATES = 96
# Degree intervals validated in the camera-gallery replay. PIL encodes hue in 0..255.
HUES = {"blue": (190, 250), "orange": (12, 42), "yellow": (42, 68)}
MEDIA = re.compile(r"/media/events/([a-f0-9]{32})/((?:frame|crop)-[0-9]+\.jpg)\Z")


def priority_color(query):
    target = predicate(query)
    if target:
        color, bag = target_fields(target)
        if color in HUES and bag:
            return color
    return None


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("颜色复核顺序计算中断")


def prioritize_color_candidates(query, rows, open_media, *, cancelled=None):
    """Return every clip_rank exactly once. open_media is EventStore.open_media_file.

    Pass all original rows (clip_rank, image, camera_id) once per job, outside
    write transactions. If interrupted the caller may use the original queue.
    """
    rows = sorted(rows, key=lambda row: row["clip_rank"])
    original = [row["clip_rank"] for row in rows]
    color = priority_color(query) if PROTECTED < len(rows) <= MAX_CANDIDATES else None
    if color is None:
        return original

    scores = foreground_color_scores(color, rows, open_media, cancelled=cancelled)
    tail = original[PROTECTED:]
    proposals = sorted(tail, key=lambda rank: -scores.get(rank, -1.))
    seen = set()
    ordered = original[:PROTECTED]
    for base, suggested in zip(tail, proposals):
        for rank in (base, suggested):
            if rank not in seen:
                seen.add(rank)
                ordered.append(rank)
    return ordered


def foreground_color_scores(color, rows, open_media, *, cancelled=None):
    """Estimate visible foreground color; this supplies scheduling evidence only."""
    import numpy as np
    from PIL import Image

    masks = {}
    full_frames = defaultdict(list)
    lo, hi = ((d * 255 + 359) // 360 for d in HUES[color])
    for row in rows:
        _check(cancelled)
        rank = row["clip_rank"]
        match = MEDIA.fullmatch(row["image"] or "")
        if not match:
            continue
        folder, filename = match.groups()
        try:
            with open_media(folder, filename) as stream, Image.open(stream) as image:
                if image.format != "JPEG" or image.width * image.height > 32_000_000:
                    continue
                dimensions = image.size
                image.draft("RGB", (160, 90))
                thumb = image.convert("RGB").resize((160, 90), Image.Resampling.BOX)
                hue, sat, value = np.asarray(thumb.convert("HSV")).transpose(2, 0, 1)
        except InterruptedError:
            raise
        except (OSError, sqlite3.Error, ValueError, SyntaxError, Image.DecompressionBombError):
            # Missing or unreadable media still gets its original review turn.
            continue
        masks[rank] = (hue >= lo) & (hue < hi) & (sat >= 65) & (value >= 50)
        if filename.startswith("frame-") and row["camera_id"]:
            full_frames[(row["camera_id"], dimensions)].append(rank)

    # Downweight colors that recur at the same location in this fixed view.
    # A stored crop has different coordinates, so only its raw color area is usable.
    scores = {rank: float(mask.mean()) for rank, mask in masks.items()}
    for members in full_frames.values():
        _check(cancelled)
        if len(members) > 1:
            weights = 1 - np.mean([masks[i] for i in members], axis=0, dtype=np.float32)
            for rank in members:
                scores[rank] = float(np.mean(masks[rank] * weights, dtype=np.float32))
    _check(cancelled)
    return scores
