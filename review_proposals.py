"""Propose every retrieved event to the VLM, preserving original CLIP ranks and evidence."""
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import sqlite3

import numpy as np

from quick_parcel_order import _model_bank
from clip_runtime.profiles import A16W8_MODEL_IDS
from clip_runtime.semantic_assets import banks_for
from review_order import HUES, MEDIA, foreground_color_scores
from vlm_runtime.attributes import PREFIX, holding_query, predicate, target_fields


BAG_ASSET = Path(__file__).resolve().parent / "clip_runtime/bag_priority.f32"
BAG_SHA = "c904d055823ce6229eacd1f6250df00d45e1ae30f20310a4d6f539704988eef6"
# Plain worn bags include shoulder/cross-body and backpack, but exclude a bag held in the hand.
WORN_BAG = re.compile(
    PREFIX + r"(?:寻找|查看)?(?:所有)?(?:身上)?(?:身背|背)"
    r"(?:(?:着|了)(?:一[只个])?(?:书包|背包|包)(?:的?(?:人员|人|行人))?"
    r"|(?:一[只个])?(?:书包|背包|包)的?(?:人员|人|行人))"
)


@lru_cache(maxsize=1)
def _bag_bank():
    data = BAG_ASSET.read_bytes()
    if hashlib.sha256(data).hexdigest() != BAG_SHA:
        return None
    # Native text encoder: backpack, cross-body, carried in one hand, no bag.
    return np.frombuffer(data, dtype="<f4").reshape(4, 512)


def _check(cancelled):
    if cancelled and cancelled():
        raise InterruptedError("候选抽取已停止")


def _exact_vectors(store, rows):
    eligible = {}
    for row in rows:
        match = MEDIA.fullmatch(row["image"] or "")
        if match:
            eligible[(row["event_id"], *match.groups())] = row["clip_rank"]
    if not eligible:
        return {}
    ids = sorted({k[0] for k in eligible})
    slots = ",".join("?" for _ in ids)
    with store.db() as db:
        raw = db.execute(f"""SELECT e.id,e.folder,COALESCE(NULLIF(f.model_crop_file,''),f.file),f.vec
            FROM events e JOIN evidence f ON f.event=e.id
            WHERE e.source_kind!='sample' AND e.id IN ({slots})""", ids)
        vectors = {}
        for eid, folder, filename, blob in raw:
            rank = eligible.get((eid, folder, filename))
            if rank is None or not isinstance(blob, bytes) or len(blob) != 2048:
                continue
            vec = np.frombuffer(blob, dtype="<f4")
            if np.isfinite(vec).all():
                vectors[rank] = vec
    return vectors


def _diverse(vectors):
    # Rank fusion of original relevance and novelty to the closest prior selection.
    # Percentile ranks make different retrieval-score ranges comparable.
    ranks = sorted(vectors)
    if len(ranks) < 2:
        return ranks
    features = np.stack([vectors[r] for r in ranks])
    cos = np.einsum("ij,kj->ik", features, features, optimize=False)
    chosen = [0]
    remaining = list(range(1, len(ranks)))
    closest = cos[0].copy()
    while remaining:
        novel = sorted(remaining, key=lambda j: (closest[j], j))
        relevance = {j:n for n,j in enumerate(remaining)}
        choice = min(enumerate(novel), key=lambda pair: (pair[0] + relevance[pair[1]], pair[1]))[1]
        chosen.append(choice)
        remaining.remove(choice)
        np.maximum(closest, cos[choice], out=closest)
    return [ranks[i] for i in chosen]


def _feedback_order(vectors, ranks):
    """Fuse CLIP rank with rank against the mean of its first five matched views."""
    seeds = [r for r in ranks[:5] if r in vectors]
    if len(seeds) < 2:
        return ranks
    keys = [r for r in ranks if r in vectors]
    features = np.stack([vectors[r] for r in keys])
    seed_sum = np.sum([vectors[r] for r in seeds], axis=0)
    centers = np.broadcast_to(seed_sum, features.shape).copy()
    for i, rank in enumerate(keys):
        if rank in seeds:
            # Comparing a seed with itself would give it an unearned vote.
            centers[i] -= features[i]
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1.e-10)
    similarity = np.einsum("ij,ij->i", features, centers, optimize=False)
    feedback_ranks = np.argsort(np.argsort(-similarity, kind="stable"))
    rank_sum = np.asarray(keys) + feedback_ranks
    return [keys[i] for i in np.argsort(rank_sum, kind="stable")]


def _alternate(ranks, suggestions):
    seen, order = set(), []
    for orig, suggested in zip(ranks, suggestions):
        for r in (orig, suggested):
            if r not in seen:
                seen.add(r)
                order.append(r)
    order.extend(r for r in ranks if r not in seen)
    return order


def proposal_order(store, hits, *, text="", reference=None, cancelled=None, interleave=True):
    """Return original one-based ranks in review order. No VLM calls or writes.

    Missing/corrupt evidence stays eligible. A supplied reference indicates image
    search; its pre-existing CLIP order supplies relevance without encoding it again.
    interleave=False exposes pure scores/diversity order, followed by missing rows.
    """
    rows = sorted((dict(clip_rank=h.get("clip_rank", n), event_id=h.get("event_id", h.get("id")),
                        image=h.get("matched_image") or h.get("image"), camera_id=h.get("camera_id"))
                   for n,h in enumerate(hits, 1)), key=lambda r: r["clip_rank"])
    ranks = [r["clip_rank"] for r in rows]
    if not 2 <= len(ranks) <= 100:
        return ranks
    _check(cancelled)
    q = re.sub(r"\s+", "", str(text or "").strip("。.!！?？ ")) if reference is None else ""
    color, bag = target_fields(predicate(q) or "")
    worn = bool(WORN_BAG.fullmatch(q))
    try:
        if color in HUES:
            scores = foreground_color_scores(color, rows, store.open_media_file, cancelled=cancelled)
            proposed = sorted(scores, key=lambda r: (-scores[r], r))
        else:
            vectors = _exact_vectors(store, rows)
            _check(cancelled)
            parcel = holding_query(q)
            if worn and "书包" not in q:
                proposed = _feedback_order(vectors, ranks)
            elif parcel or bag or worn:
                model_bank = _model_bank(store.clip)
                if model_bank is None or not vectors:
                    return ranks
                raw = getattr(store.clip, "raw", store.clip)
                if parcel:
                    anchors = model_bank
                elif getattr(raw, "model_id", None) in A16W8_MODEL_IDS:
                    anchors = banks_for(raw)["bag"]
                else:
                    anchors = _bag_bank()
                if anchors is None:
                    return ranks
                keys = sorted(vectors)
                s = np.einsum("ij,kj->ik", np.stack([vectors[k] for k in keys]), anchors, optimize=False)
                if parcel:
                    margin = .5*s[:,0] + .5*(s[:,1:3].max(axis=1) - s[:,3:].max(axis=1))
                else:
                    positive = [0,1] if worn else [0] if bag == "backpack" else [1]
                    negative = [i for i in range(4) if i not in positive]
                    margin = s[:,positive].max(axis=1) - s[:,negative].max(axis=1)
                proposed = [keys[i] for i in np.argsort(-margin, kind="stable")]
            else:
                proposed = _diverse(vectors)
        _check(cancelled)
        if interleave:
            return _alternate(ranks, proposed)
        scored = set(proposed)
        return proposed + [r for r in ranks if r not in scored]
    except InterruptedError:
        raise
    except (OSError, sqlite3.Error, ValueError):
        return ranks
