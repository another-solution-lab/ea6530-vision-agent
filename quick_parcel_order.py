"""Order fresh review slots for a simple held-carton quick search using the exact displayed view."""

import hashlib
from functools import lru_cache
from pathlib import Path
import os
import re
import sqlite3

import numpy as np

from vlm_runtime.attributes import holding_query
from clip_runtime.profiles import A16W8_MODEL_IDS, FP16
from clip_runtime.semantic_assets import banks_for


ROOT = Path(__file__).resolve().parent
MODEL_ID = FP16.model_id
MODEL_HASHES = FP16.hashes
BANK_SHA = "971ceeec89f0a1d0f0ec7f4fe5d5f3b056417265d0af0682cc74b6d413f34e25"
MEDIA = re.compile(r"/media/events/([a-f0-9]{32})/((?:crop|frame)-[0-9]+\.jpg)\Z")


@lru_cache(maxsize=2)
def _bank(bank_path, bank_stat):
    data = bank_path.read_bytes()
    if len(data) != 6 * 512 * 4 or hashlib.sha256(data).hexdigest() != BANK_SHA:
        return None
    # Canonical held-carton query; held in hands / carried in arms;
    # carton on floor / on table / empty hands. All are real board text encodings.
    return np.frombuffer(data, dtype="<f4").reshape(6,512)


def _model_bank(clip):
    raw = getattr(clip, "raw", clip)
    if getattr(raw, "model_id", None) in A16W8_MODEL_IDS:
        return banks_for(raw)["parcel"]
    if getattr(raw, "model_id", None) != MODEL_ID or getattr(raw, "backend", None) != "ea6530-npu":
        return None
    folder = Path(getattr(raw, "model_dir", None) or os.environ.get("CLIP_MODEL_DIR") or ROOT / "models")
    try:
        # deploy.sh checks the actual NB/vocabulary bytes against this manifest.
        hashes = {name.lstrip("*"): digest for digest, name in
                  (line.split() for line in (folder / "CNCLIP.sha256").read_text().splitlines())}
        if hashes != MODEL_HASHES:
            return None
        path = ROOT / "clip_runtime" / "parcel_priority.f32"
        stat = path.stat()
        return _bank(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    except (OSError, ValueError):
        return None


def prioritize_parcel_candidates(query, rows, store):
    """Return CLIP ranks of eligible rows; called once after cache reuse in quick text mode.

    The first fresh slot retains CLIP's preference. The remaining slots use
    parcel-specific contrasts. This function cannot run or persist a verdict.
    """
    ordered = sorted(rows, key=lambda r: r["clip_rank"])
    ranks = [r["clip_rank"] for r in ordered]
    if len(ranks) < 3 or len(ranks) > 12 or not holding_query(query):
        return ranks
    bank = _model_bank(store.clip)
    if bank is None:
        return ranks
    scores = {}
    try:
        with store.db() as db:
            for row in ordered[1:]:
                match = MEDIA.fullmatch(row["image"] or "")
                if not match:
                    return ranks
                folder, image = match.groups()
                saved = db.execute("""SELECT f.vec FROM evidence f JOIN events e ON e.id=f.event
                    WHERE f.event=? AND e.folder=? AND e.source_kind!='sample'
                    AND COALESCE(NULLIF(f.model_crop_file,''), f.file)=?""",
                    (row["event_id"], folder, image)).fetchone()
                if saved is None or not isinstance(saved[0], bytes) or len(saved[0]) != 512 * 4:
                    return ranks
                vec = np.frombuffer(saved[0], dtype="<f4")
                if not np.isfinite(vec).all():
                    return ranks
                cos = np.einsum("ij,j->i", bank, vec, optimize=False)
                scores[row["clip_rank"]] = float(.5*cos[0] + .5*(np.max(cos[1:3])-np.max(cos[3:])))
    except sqlite3.Error:
        return ranks
    # Stable ties retain the original CLIP order of these pending rows.
    return ranks[:1] + sorted(ranks[1:], key=lambda rank: -scores[rank])
