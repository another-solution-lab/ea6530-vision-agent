"""Production two-stage structured indexing & sub-100ms hybrid search service for EM20-DK.

Stage 1 (Fast Path, ~250ms/event):
  - Native YOLO26s-640 FP16 on NPU Core 1 (~86ms)
  - Spatial person-item ownership graph + interior HSV color + 15.7 KiB PA-100K Linear Probe (CPU)
  - Per-person & head-crop CLIP-d-extend embeddings on NPU Core 0 (via ScheduledClip)
  - Immediately persisted to SQLite + in-memory index so new events are searchable in < 0.5s.

Stage 2 (Low-Priority Background VLM Enrichment):
  - Leases the shared resident InternVL3.5-1B (flash64-a16w8) via AgentRuntime.ranking_model()
    so live cameras, interactive searches, and foreground tasks always win priority.
  - Verifies borderline pets/two-wheelers/carrying items and extracts single-person structured
    attributes, then re-fuses and atomically updates SQLite + in-memory cache.
"""
import json
import logging
import os
from pathlib import Path
import queue
import threading
import time

import numpy as np
from PIL import Image, ImageOps

from .best_shot import frame_sharpness
from .hybrid_search import HybridSearchEngine
from .parser_repair import repair_saved_negatives
from .indexer import StructuredEventIndexer, _encode_bytes_clip, _unit, fuse_person_attributes, parse_pet_vlm_note
from .person_features import (
    PersonAttrLinearProbe,
    PersonClipProber,
    VLM_CARRY_VERIFY_PROMPT,
    VLM_LAPTOP_VERIFY_PROMPT,
    VLM_PERSON_BODY_PROMPT,
    VLM_PET_VERIFY_PROMPT,
    VLM_TWOWHEEL_PROMPT,
    analyze_garment_colors,
    bind_items_to_persons,
    box_area,
    filter_person_boxes,
    make_crop_bytes,
    parse_vlm_person_answer,
)
from .query_parser import parse_query
from .job_queue import IndexJobs
from .vlm_memo import VlmMemo,model_identity

LOG = logging.getLogger(__name__)
STRUCTURED_VERSION = 1
DEFAULT_YOLO_MODEL = Path("/opt/ea6530-semantic-demo/models/detector/yolo26s_dense_float16.nb")
FALLBACK_YOLO_MODEL = Path("/root/yolo26s_bench_20261116/models/yolo26s_dense_float16.nb")

ITEM_LABELS = {
    "backpack": "backpack",
    "handbag": "handbag",
    "umbrella": "umbrella",
    "cell phone": "phone",
    "laptop": "laptop",
}
ITEM_CN = {
    "backpack": "双肩包或背包",
    "handbag": "手提包或挎包",
    "umbrella": "雨伞",
    "phone": "手机",
    "laptop": "笔记本电脑",
}


def resolve_yolo_model_path() -> Path | None:
    env = os.getenv("EA_YOLO_MODEL")
    candidates = [Path(env)] if env else []
    candidates.extend([DEFAULT_YOLO_MODEL, FALLBACK_YOLO_MODEL])
    for p in candidates:
        if p and p.is_file():
            return p
    return None


def ensure_structured_schema(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS event_structured (
        event_id INTEGER PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
        version INTEGER NOT NULL,
        stage INTEGER NOT NULL,
        best_file TEXT NOT NULL,
        sharpness REAL NOT NULL,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        scene_scores TEXT NOT NULL,
        present_items TEXT NOT NULL,
        unowned_items TEXT NOT NULL,
        objects_json TEXT NOT NULL,
        frame_vec BLOB,
        updated_at REAL NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_event_structured_stage ON event_structured(stage, event_id DESC);
    CREATE TABLE IF NOT EXISTS event_persons (
        event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
        person_id INTEGER NOT NULL,
        bbox_json TEXT NOT NULL,
        det_score REAL NOT NULL,
        rel_area REAL NOT NULL,
        clip_attrs_json TEXT NOT NULL,
        probe_scores_json TEXT NOT NULL,
        vlm_attrs_json TEXT,
        vlm_raw_body TEXT,
        spatial_items_json TEXT NOT NULL,
        vlm_carry_checks_json TEXT NOT NULL,
        fused_json TEXT NOT NULL,
        body_vec BLOB NOT NULL,
        head_vec BLOB NOT NULL,
        PRIMARY KEY (event_id, person_id)
    );
    CREATE INDEX IF NOT EXISTS idx_event_persons_event ON event_persons(event_id);
    """)


def persist_structured_record(db, event_id: int, record: dict, vectors: dict, *, stage: int):
    fvec = vectors.get("frame_vec")
    fblob = np.ascontiguousarray(fvec, dtype="<f4").tobytes() if fvec is not None else None
    db.execute(
        """INSERT INTO event_structured
           (event_id, version, stage, best_file, sharpness, width, height,
            scene_scores, present_items, unowned_items, objects_json, frame_vec, updated_at)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(event_id) DO UPDATE SET
             version=excluded.version,
             stage=excluded.stage,
             best_file=excluded.best_file,
             sharpness=excluded.sharpness,
             width=excluded.width,
             height=excluded.height,
             scene_scores=excluded.scene_scores,
             present_items=excluded.present_items,
             unowned_items=excluded.unowned_items,
             objects_json=excluded.objects_json,
             frame_vec=COALESCE(excluded.frame_vec, event_structured.frame_vec),
             updated_at=excluded.updated_at""",
        (
            int(event_id),
            STRUCTURED_VERSION,
            int(stage),
            str(record.get("best_file") or Path(record.get("best_frame") or "frame-1.jpg").name),
            float(record.get("sharpness", 0.0)),
            int(record.get("width", 0)),
            int(record.get("height", 0)),
            json.dumps(record["scene_scores"], ensure_ascii=False, separators=(",", ":")),
            json.dumps(record["present_items"], ensure_ascii=False, separators=(",", ":")),
            json.dumps(record.get("unowned_items", []), ensure_ascii=False, separators=(",", ":")),
            json.dumps(record.get("objects", []), ensure_ascii=False, separators=(",", ":")),
            fblob,
            time.time(),
        ),
    )
    db.execute("DELETE FROM event_persons WHERE event_id=?", (int(event_id),))
    pvecs = vectors.get("person_vecs", [])
    hvecs = vectors.get("head_vecs", [])
    rows = []
    for idx, p in enumerate(record.get("persons", [])):
        bv = np.ascontiguousarray(pvecs[idx], dtype="<f4").tobytes() if idx < len(pvecs) else b""
        hv = np.ascontiguousarray(hvecs[idx], dtype="<f4").tobytes() if idx < len(hvecs) else b""
        rows.append((
            int(event_id),
            int(p["person_id"]),
            json.dumps(p["bbox"], separators=(",", ":")),
            float(p["det_score"]),
            float(p["rel_area"]),
            json.dumps(p["clip_attrs"], ensure_ascii=False, separators=(",", ":")),
            json.dumps(p.get("probe_scores", {}), ensure_ascii=False, separators=(",", ":")),
            json.dumps(p["vlm_attrs"], ensure_ascii=False, separators=(",", ":")) if p.get("vlm_attrs") else None,
            p.get("vlm_raw_body") or "",
            json.dumps(p.get("spatial_items", {}), ensure_ascii=False, separators=(",", ":")),
            json.dumps(p.get("vlm_carry_checks", {}), ensure_ascii=False, separators=(",", ":")),
            json.dumps(p["fused"], ensure_ascii=False, separators=(",", ":")),
            bv,
            hv,
        ))
    if rows:
        db.executemany(
            """INSERT INTO event_persons
               (event_id, person_id, bbox_json, det_score, rel_area,
                clip_attrs_json, probe_scores_json, vlm_attrs_json, vlm_raw_body,
                spatial_items_json, vlm_carry_checks_json, fused_json, body_vec, head_vec)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )


def needs_stage2_vlm(record: dict) -> bool:
    """Return True if this Stage-1 event benefits from background VLM boundary or person enrichment."""
    for o in record.get("objects", []):
        lbl, sc = o.get("label"), float(o.get("score", 0.0))
        area = float(o.get("rel_area", 0.0))
        if lbl in ("cat", "dog") and sc >= 0.22 and (sc < 0.84 or area < 0.05):
            return True
        if lbl == "motorcycle" and 0.30 <= sc < 0.78 and area >= 0.015:
            return True
    for p in record.get("persons", []):
        if float(p.get("rel_area", 0.0)) >= 0.015:
            return True
        for itype, sp in (p.get("spatial_items") or {}).items():
            if itype == "phone" and sp["relation"] == "strong" and sp["det_score"] >= 0.32:
                continue
            if itype == "laptop" and sp["relation"] == "strong" and sp["det_score"] >= 0.45:
                continue
            if sp["relation"] == "borderline" or sp["det_score"] < 0.48 or itype in ("umbrella", "laptop"):
                return True
    return False


class StructuredIndexService:
    """Manages YOLO26s-640 + Linear Probe + Hybrid Search + Background VLM Enrichment."""

    def __init__(self, store, clip, agent_runtime=None, log=None, *, search_clip=None):
        self.store = store
        self.clip = clip
        self.search_clip = search_clip if search_clip is not None else clip
        self.agent_runtime = agent_runtime
        self.log = log
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.yolo = None
        self.yolo_error = ""
        self.prober = None
        self.linear_probe = PersonAttrLinearProbe()
        self.records = {}   # int(event_id) -> structured record dict
        self.vectors = {}   # int(event_id) -> {"frame_vec", "person_vecs", "head_vecs"}
        self.stage_counts = {1: 0, 2: 0}
        self._stage1_queue = queue.Queue(maxsize=256)
        self._stage2_cond = threading.Condition()
        self._stage1_thread = None
        self._stage2_thread = None
        self._init_done = False

        with self.store.db() as db:
            ensure_structured_schema(db)
        self.jobs = IndexJobs(self.store.db)
        self.vlm_memo=VlmMemo(self.store.db)
        self.vlm_actual_calls=0;self.vlm_cache_hits=0
        self.parser_repair=repair_saved_negatives(self.store.db)
        self._load_cache()
        self.jobs.reconcile()
        self._next_reconcile = time.monotonic() + 10
        self._start_workers()

    def _init_models(self):
        if self._init_done:
            return
        self._init_done = True
        model_path = resolve_yolo_model_path()
        if model_path is None:
            self.yolo_error = "未找到 YOLO26s-640 检测模型"
            LOG.warning("结构化检索引擎跳过检测器加载：%s", self.yolo_error)
            return
        try:
            from yolo_runtime import Yolo26Detector
            self.yolo = Yolo26Detector(str(model_path), core=1)
            self.prober = PersonClipProber(self.clip)
            LOG.info("结构化检索引擎已就绪: YOLO26s-640 (core=1) + LinearProbe=%s", self.linear_probe.enabled)
        except Exception as exc:
            self.yolo_error = f"{type(exc).__name__}: {exc}"
            LOG.warning("YOLO26s 检测器初始化失败（保留只读结构化缓存）：%s", self.yolo_error)

    def _load_cache(self):
        recs = {}
        vecs = {}
        scount = {1: 0, 2: 0}
        with self.store.db() as db:
            rows = db.execute(
                """SELECT s.*, e.folder FROM event_structured s
                   JOIN events e ON e.id=s.event_id
                   WHERE e.source_kind!='sample'"""
            ).fetchall()
            for r in rows:
                eid = int(r["event_id"])
                st = int(r["stage"])
                scount[st] = scount.get(st, 0) + 1
                recs[eid] = {
                    "event_id": eid,
                    "stage": st,
                    "best_file": r["best_file"],
                    "folder": r["folder"],
                    "sharpness": float(r["sharpness"]),
                    "width": int(r["width"]),
                    "height": int(r["height"]),
                    "scene_scores": json.loads(r["scene_scores"]),
                    "present_items": json.loads(r["present_items"]),
                    "unowned_items": json.loads(r["unowned_items"]),
                    "objects": json.loads(r["objects_json"]),
                    "persons": [],
                }
                fv = np.frombuffer(r["frame_vec"], dtype="<f4").copy() if r["frame_vec"] else None
                vecs[eid] = {"frame_vec": fv, "person_vecs": [], "head_vecs": []}

            prows = db.execute(
                "SELECT * FROM event_persons ORDER BY event_id, person_id"
            ).fetchall()
            for pr in prows:
                eid = int(pr["event_id"])
                if eid not in recs:
                    continue
                recs[eid]["persons"].append({
                    "person_id": int(pr["person_id"]),
                    "bbox": json.loads(pr["bbox_json"]),
                    "det_score": float(pr["det_score"]),
                    "rel_area": float(pr["rel_area"]),
                    "clip_attrs": json.loads(pr["clip_attrs_json"]),
                    "probe_scores": json.loads(pr["probe_scores_json"]),
                    "vlm_attrs": json.loads(pr["vlm_attrs_json"]) if pr["vlm_attrs_json"] else None,
                    "vlm_raw_body": pr["vlm_raw_body"] or "",
                    "spatial_items": json.loads(pr["spatial_items_json"]),
                    "vlm_carry_checks": json.loads(pr["vlm_carry_checks_json"]),
                    "fused": json.loads(pr["fused_json"]),
                })
                vecs[eid]["person_vecs"].append(np.frombuffer(pr["body_vec"], dtype="<f4").copy() if pr["body_vec"] else None)
                vecs[eid]["head_vecs"].append(np.frombuffer(pr["head_vec"], dtype="<f4").copy() if pr["head_vec"] else None)

        with self.lock:
            self.records = recs
            self.vectors = vecs
            self.stage_counts = scount
        LOG.info("已加载结构化事件缓存: total=%d (stage1=%d, stage2=%d)", len(recs), scount.get(1, 0), scount.get(2, 0))

    def _start_workers(self):
        if getattr(self.clip, "backend", "") != "ea6530-npu":
            return
        self._stage1_thread = threading.Thread(target=self._stage1_loop, name="structured-stage1", daemon=True)
        self._stage1_thread.start()
        if self.agent_runtime is not None and os.getenv("EA_STRUCTURED_AUTO_ENRICH", "1") == "1":
            self._stage2_thread = threading.Thread(target=self._stage2_loop, name="structured-stage2", daemon=True)
            self._stage2_thread.start()

    def enqueue_event(self, event_id: int):
        """Schedule a newly saved event for immediate Stage-1 structured indexing."""
        try:
            self.jobs.enqueue(event_id, 1)
        except Exception as exc:
            # The original event is already durable; the periodic anti-join repairs
            # this publish/enqueue gap without aborting a camera's capture loop.
            self._next_reconcile = 0
            LOG.warning("事件 %s 等待索引队列恢复: %s", event_id, type(exc).__name__)
            if self.log is not None:
                self.log.record("index", "", "事件已保存，等待恢复索引", event_id=event_id,
                                error=type(exc).__name__)
        try:
            self._stage1_queue.put_nowait(int(event_id))
        except queue.Full:
            pass  # This bounded queue is only a wakeup hint; SQLite retains every job.

    def _enqueue_stage2(self, event_id: int):
        self.jobs.enqueue(event_id, 2)
        with self._stage2_cond:
            self._stage2_cond.notify()

    def _resolve_event_frames(self, event_id: int):
        with self.store.db() as db:
            row = db.execute(
                """SELECT e.id, e.folder, e.peak_file,
                          COALESCE(e.media_root_id,(SELECT id FROM event_media_roots WHERE path=?)) AS rid
                   FROM events e WHERE e.id=? AND e.source_kind!='sample'""",
                (str(self.store.media), int(event_id)),
            ).fetchone()
            if row is None:
                return None, None, []
            root = db.execute("SELECT path FROM event_media_roots WHERE id=?", (row["rid"],)).fetchone()
            if root is None:
                return None, None, []
            ev_rows = db.execute(
                "SELECT file, offset, vec FROM evidence WHERE event=? ORDER BY offset",
                (int(event_id),),
            ).fetchall()
        base = Path(root["path"]) / row["folder"]
        frames = []
        for er in ev_rows:
            fp = base / er["file"]
            if fp.is_file():
                frames.append((er["file"], str(fp), float(er["offset"]), er["vec"]))
        if not frames:
            fp = base / row["peak_file"]
            if fp.is_file():
                frames.append((row["peak_file"], str(fp), 0.0, None))
        return row["folder"], row["peak_file"], frames

    def index_event_stage1(self, event_id: int) -> bool:
        self._init_models()
        if self.yolo is None or self.prober is None:
            return False
        folder, peak_file, frames = self._resolve_event_frames(event_id)
        if not frames:
            return False
        # Pick sharpest frame among evidence frames (Best-Shot!)
        best_item = max(frames, key=lambda x: frame_sharpness(x[1]))
        best_file, best_path, _, existing_vec_blob = best_item
        sharp = frame_sharpness(best_path)

        dets, width, height = self.yolo.detect(best_path, conf_thresh=0.18, commercial_only=True)
        with Image.open(best_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")

        if existing_vec_blob is not None and len(existing_vec_blob) == 512 * 4:
            frame_vec = _unit(np.frombuffer(existing_vec_blob, dtype="<f4").copy())
        else:
            frame_vec = _unit(self.clip.image(best_path))

        objects = []
        cat_score = dog_score = car_bus_truck_score = fuel_moto_score = bicycle_score = 0.0
        present_items = {}
        for d in dets:
            lbl, sc = d["label"], float(d["score"])
            obj = dict(d)
            obj["verified_label"] = lbl
            if lbl in ("car", "bus", "truck") and sc >= 0.24:
                car_bus_truck_score = max(car_bus_truck_score, sc)
            elif lbl == "bicycle" and sc >= 0.24:
                bicycle_score = max(bicycle_score, sc)
            elif lbl == "motorcycle" and sc >= 0.25:
                fuel_moto_score = max(fuel_moto_score, sc)
            elif lbl == "cat" and sc >= 0.22:
                cat_score = max(cat_score, sc)
            elif lbl == "dog" and sc >= 0.22:
                dog_score = max(dog_score, sc)
            elif lbl in ITEM_LABELS and sc >= 0.22:
                it = ITEM_LABELS[lbl]
                present_items[it] = max(present_items.get(it, 0.0), sc)
            if sc >= 0.20:
                objects.append({k: obj[k] for k in ("label", "verified_label", "score", "bbox", "rel_area") if k in obj})

        person_dets = filter_person_boxes(dets, width, height)
        per_person_spatial, unowned_items = bind_items_to_persons(dets, person_dets, frame_width=width)

        persons_out, person_vecs, head_vecs = [], [], []
        for pidx, pdet in enumerate(person_dets):
            pb = pdet["bbox"]
            body_bytes = make_crop_bytes(rgb, pb, pad_x=0.10, pad_top=0.08, pad_bot=0.05, top_frac=1.0, fmt="JPEG")
            head_bytes = make_crop_bytes(rgb, pb, pad_x=0.08, pad_top=0.10, pad_bot=0.0, top_frac=0.40, fmt="JPEG")
            body_vec = _encode_bytes_clip(self.clip, body_bytes)
            head_vec = _encode_bytes_clip(self.clip, head_bytes)
            upper_hsv, lower_hsv = analyze_garment_colors(rgb, pb)
            clip_attrs = self.prober.score_person(body_vec, head_vec, upper_hsv, lower_hsv)
            probe_scores = self.linear_probe.score(body_vec, head_vec) if self.linear_probe else {}
            spatial_map = per_person_spatial[pidx]
            fused = fuse_person_attributes(clip_attrs, None, spatial_map, {}, probe_scores=probe_scores)
            persons_out.append({
                "person_id": pidx,
                "bbox": pb,
                "det_score": pdet["score"],
                "rel_area": pdet["rel_area"],
                "clip_attrs": clip_attrs,
                "probe_scores": probe_scores,
                "vlm_attrs": None,
                "vlm_raw_body": "",
                "spatial_items": spatial_map,
                "vlm_carry_checks": {},
                "fused": fused,
            })
            person_vecs.append(body_vec)
            head_vecs.append(head_vec)

        record = {
            "event_id": int(event_id),
            "stage": 1,
            "best_file": best_file,
            "folder": folder,
            "sharpness": round(sharp, 2),
            "width": width,
            "height": height,
            "scene_scores": {
                "car_bus_truck": round(car_bus_truck_score, 4),
                "motor_vehicle": round(max(car_bus_truck_score, fuel_moto_score), 4),
                "fuel_motorcycle": round(fuel_moto_score, 4),
                "bicycle": round(bicycle_score, 4),
                "e_bike": 0.0,
                "non_motor_vehicle": round(bicycle_score, 4),
                "cat": round(cat_score, 4),
                "dog": round(dog_score, 4),
                "pet": round(max(cat_score, dog_score), 4),
            },
            "present_items": {k: round(v, 4) for k, v in present_items.items()},
            "unowned_items": unowned_items,
            "objects": objects,
            "persons": persons_out,
        }
        vecs = {"frame_vec": frame_vec, "person_vecs": person_vecs, "head_vecs": head_vecs}
        stage = 1 if needs_stage2_vlm(record) else 2
        record["stage"] = stage

        with self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            persist_structured_record(db, event_id, record, vecs, stage=stage)
        with self.lock:
            prev = self.records.get(int(event_id))
            if prev:
                ps = prev.get("stage", 1)
                self.stage_counts[ps] = max(0, self.stage_counts.get(ps, 0) - 1)
            self.records[int(event_id)] = record
            self.vectors[int(event_id)] = vecs
            self.stage_counts[stage] = self.stage_counts.get(stage, 0) + 1

        if stage == 1:
            self._enqueue_stage2(event_id)
        return True

    def _vlm_ask_one(self, img_bytes: bytes, prompt: str) -> str | None:
        """Lease one hot VLM call via AgentRuntime; yields cleanly to live cameras & interactive queries."""
        if self.agent_runtime is None or self.stop.is_set():
            return None
        runner=getattr(self.agent_runtime,'runner',None)
        key=None
        if runner is not None:
            key=self.vlm_memo.key(img_bytes,prompt,model_identity(runner.model_dir))
            cached=self.vlm_memo.get(key)
            if cached is not None:
                self.vlm_cache_hits+=1
                return cached['answer'].strip()
        deadline = time.monotonic() + 25.0
        while not self.stop.is_set() and time.monotonic() < deadline:
            with self.agent_runtime.ranking_model(cancelled=self.stop.is_set) as runner:
                if runner is not None:
                    key=key or self.vlm_memo.key(img_bytes,prompt,model_identity(runner.model_dir))
                    res = runner.ask(
                        img_bytes,
                        prompt,
                        cancelled=lambda: self.stop.is_set() or self.agent_runtime.ranking_cancelled(),
                    )
                    if res.get('executed')is not True:return None
                    self.vlm_actual_calls+=1
                    self.vlm_memo.put(key,res)
                    return (res.get("answer") or "").strip()
            self.stop.wait(0.1)
        return None

    def enrich_event_stage2(self, event_id: int) -> bool:
        with self.lock:
            rec0 = self.records.get(int(event_id))
            vecs = self.vectors.get(int(event_id))
        if rec0 is None or vecs is None or rec0.get("stage", 1) >= 2:
            return False
        folder, _, frames = self._resolve_event_frames(event_id)
        if not frames:
            return False
        best_path = next((p for f, p, _, _ in frames if f == rec0["best_file"]), frames[0][1])
        with Image.open(best_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")

        rec = json.loads(json.dumps(rec0))
        width, height = rec["width"], rec["height"]
        frame_area = max(1.0, float(width * height))
        cat_score = dog_score = 0.0
        car_bus_truck_score = float(rec["scene_scores"].get("car_bus_truck", 0.0))
        bicycle_score = float(rec["scene_scores"].get("bicycle", 0.0))
        fuel_moto_score = ebike_score = 0.0

        # 1. Boundary object verification (pets & ambiguous two-wheelers)
        for o in rec["objects"]:
            lbl, sc = o["label"], float(o["score"])
            area = float(o.get("rel_area", 0.0))
            if lbl == "motorcycle" and sc >= 0.25:
                if 0.30 <= sc < 0.78 and area >= 0.015:
                    crop = make_crop_bytes(rgb, o["bbox"], pad_x=0.22, pad_top=0.22, pad_bot=0.22, fmt="PNG")
                    ans = self._vlm_ask_one(crop, VLM_TWOWHEEL_PROMPT)
                    if ans is None:
                        return False  # Preempted by live load; retry later
                    o["vlm_note"] = ans[:80]
                    if "电动自行车" in ans or "自行车" in ans or "单车" in ans or ("电动" in ans and "摩托" not in ans):
                        o["verified_label"] = "e_bike"
                        ebike_score = max(ebike_score, sc)
                    else:
                        o["verified_label"] = "fuel_motorcycle"
                        fuel_moto_score = max(fuel_moto_score, sc)
                else:
                    fuel_moto_score = max(fuel_moto_score, sc)
            elif lbl in ("cat", "dog") and sc >= 0.22:
                if sc < 0.84 or area < 0.05:
                    pad = 0.65 if area < 0.15 else 0.30
                    crop = make_crop_bytes(rgb, o["bbox"], pad_x=pad, pad_top=pad, pad_bot=pad, fmt="PNG")
                    ans = self._vlm_ask_one(crop, VLM_PET_VERIFY_PROMPT)
                    if ans is None:
                        return False
                    ver = parse_pet_vlm_note(lbl, sc, ans)
                    o["verified_label"] = ver
                    o["vlm_note"] = ans[:80]
                    if ver == "cat":
                        cat_score = max(cat_score, max(sc, 0.72))
                    elif ver == "dog":
                        dog_score = max(dog_score, max(sc, 0.72))
                else:
                    if lbl == "cat":
                        cat_score = max(cat_score, sc)
                    else:
                        dog_score = max(dog_score, sc)

        rec["scene_scores"].update({
            "car_bus_truck": round(car_bus_truck_score, 4),
            "motor_vehicle": round(max(car_bus_truck_score, fuel_moto_score), 4),
            "fuel_motorcycle": round(fuel_moto_score, 4),
            "bicycle": round(bicycle_score, 4),
            "e_bike": round(ebike_score, 4),
            "non_motor_vehicle": round(max(bicycle_score, ebike_score), 4),
            "cat": round(cat_score, 4),
            "dog": round(dog_score, 4),
            "pet": round(max(cat_score, dog_score), 4),
        })

        # 2. Per-person single-crop VLM extraction & borderline carrying verification
        pres = dict(rec["present_items"])
        for p in rec["persons"]:
            pb = p["bbox"]
            sp_map = p.get("spatial_items") or {}
            vchk = dict(p.get("vlm_carry_checks") or {})
            for itype, sp in sp_map.items():
                if itype == "phone" and sp["relation"] == "strong" and sp["det_score"] >= 0.32:
                    continue
                if itype == "laptop" and sp["relation"] == "strong" and sp["det_score"] >= 0.45:
                    continue
                ob_rel_area = box_area(sp["box"]) / frame_area
                if sp["relation"] == "borderline" or sp["det_score"] < 0.48 or ob_rel_area < 0.003 or itype in ("umbrella", "laptop"):
                    ib = sp["box"]
                    ub = [min(pb[0], ib[0]), min(pb[1], ib[1]), max(pb[2], ib[2]), max(pb[3], ib[3])]
                    crop = make_crop_bytes(rgb, ub, pad_x=0.10, pad_top=0.10, pad_bot=0.08, fmt="PNG")
                    prompt = VLM_LAPTOP_VERIFY_PROMPT if itype == "laptop" else VLM_CARRY_VERIFY_PROMPT.format(item_cn=ITEM_CN.get(itype, itype))
                    ans = self._vlm_ask_one(crop, prompt)
                    if ans is None:
                        return False
                    up = ans.upper().lstrip()
                    if up.startswith(("B", "C")) or "B." in up[:12] or "C." in up[:12]:
                        vchk[itype] = False
                    elif up.startswith("A") or "A." in up[:12]:
                        vchk[itype] = True
            p["vlm_carry_checks"] = vchk

            if float(p.get("rel_area", 0.0)) >= 0.015:
                crop = make_crop_bytes(rgb, pb, pad_x=0.12, pad_top=0.10, pad_bot=0.06, top_frac=1.0, fmt="PNG")
                ans = self._vlm_ask_one(crop, VLM_PERSON_BODY_PROMPT)
                if ans is None:
                    return False
                p["vlm_raw_body"] = ans[:220]
                va = parse_vlm_person_answer(ans, "")
                p["vlm_attrs"] = va
                cm = (p.get("clip_attrs") or {}).get("carry_margins", {})
                for c_it in va.get("carrying", []):
                    if c_it == "laptop" and float(cm.get("laptop", -0.1)) < -0.02:
                        continue
                    if c_it in ("laptop", "backpack", "handbag", "umbrella"):
                        pres[c_it] = max(pres.get(c_it, 0.0), 0.72)

            p["fused"] = fuse_person_attributes(
                p["clip_attrs"],
                p.get("vlm_attrs"),
                sp_map,
                vchk,
                probe_scores=p.get("probe_scores"),
            )

        rec["present_items"] = pres
        rec["stage"] = 2
        with self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            persist_structured_record(db, event_id, rec, vecs, stage=2)
        with self.lock:
            self.records[int(event_id)] = rec
            self.stage_counts[1] = max(0, self.stage_counts.get(1, 0) - 1)
            self.stage_counts[2] = self.stage_counts.get(2, 0) + 1
        return True

    def _stage1_loop(self):
        # Small startup delay so cameras connect first
        if self.stop.wait(2.5):
            return
        self._init_models()
        while not self.stop.is_set():
            try:
                if time.monotonic() >= self._next_reconcile:
                    self.jobs.reconcile()
                    self._next_reconcile = time.monotonic() + 10
                eid = self.jobs.claim(1)
            except Exception:
                LOG.warning("结构化任务队列读取失败，稍后重试", exc_info=True)
                self.stop.wait(2)
                continue
            if eid is None:
                try:
                    self._stage1_queue.get(timeout=1.5)
                except queue.Empty:
                    pass
                continue
            try:
                ok = self.index_event_stage1(eid)
                self.jobs.finish(eid, 1, ok)
            except Exception as exc:
                self.jobs.finish(eid, 1, False, type(exc).__name__)
                LOG.warning("事件 %s Stage-1 结构化索引失败", eid, exc_info=True)

    def _stage2_loop(self):
        # Wait for VLM residency to warm up before gentle background enrichment
        if self.stop.wait(12.0):
            return
        while not self.stop.is_set():
            try:
                eid = self.jobs.claim(2)
            except Exception:
                LOG.warning("后台细化队列读取失败，稍后重试", exc_info=True)
                self.stop.wait(2)
                continue
            if eid is None:
                with self._stage2_cond:
                    self._stage2_cond.wait(timeout=5.0)
                continue
            try:
                ok = self.enrich_event_stage2(eid)
                self.jobs.finish(eid, 2, ok)
                if not ok:
                    self.stop.wait(3.0)
                else:
                    self.stop.wait(0.05)
            except Exception as exc:
                self.jobs.finish(eid, 2, False, type(exc).__name__)
                LOG.warning("事件 %s Stage-2 VLM 细化暂缓", eid, exc_info=True)
                self.stop.wait(5.0)

    def indexed_count(self) -> int:
        with self.lock:
            return len(self.records)

    def status(self) -> dict:
        with self.lock:
            total = len(self.records)
            s1 = self.stage_counts.get(1, 0)
            s2 = self.stage_counts.get(2, 0)
            evidence_events = sum(bool(
                any(p.get("vlm_raw_body") or p.get("vlm_carry_checks") for p in r.get("persons", []))
                or any(o.get("vlm_note") for o in r.get("objects", []))
            ) for r in self.records.values() if r.get("stage") == 2)
        return {
            "enabled": True,
            "detector": "YOLO26s-640-FP16" if self.yolo is not None else "cached_only",
            "detector_error": self.yolo_error or None,
            "linear_probe": self.linear_probe.enabled,
            "parser_repair":self.parser_repair,
            "indexed_events": total,
            "stage1_fast": s1,
            "stage2_complete": s2,
            "stage2_vlm_enriched": evidence_events,
            "stage2_without_vlm_evidence": max(0, s2 - evidence_events),
            "vlm_actual_calls":self.vlm_actual_calls,
            "vlm_exact_cache_hits":self.vlm_cache_hits,
            **self.jobs.status(),
        }

    def search_structured(
        self,
        text: str,
        *,
        camera_id="",
        start_ts=None,
        end_ts=None,
        event_type=None,
        limit=None,
    ):
        """Run < 50ms structured hybrid search for Scenarios 1–5; returns None for open_clip queries."""
        parsed = parse_query(text)
        if parsed.route not in ("category_event", "item_presence", "person_query"):
            return None
        with self.lock:
            if not self.records:
                return None

        t0 = time.monotonic()
        has_filters = bool(camera_id or start_ts is not None or end_ts is not None or event_type)
        if has_filters:
            where, params = self.store._filters(camera_id, start_ts, end_ts, event_type)
            with self.store.db() as db:
                allowed = {
                    int(r[0])
                    for r in db.execute("SELECT e.id FROM events e WHERE " + where, params)
                }
            with self.lock:
                sub_records = {eid: self.records[eid] for eid in allowed if eid in self.records}
                sub_vectors = {eid: self.vectors[eid] for eid in sub_records}
        else:
            with self.lock:
                # A background worker may publish a new event during iteration.
                sub_records = dict(self.records)
                sub_vectors = dict(self.vectors)

        if not sub_records:
            return None

        engine = HybridSearchEngine(sub_records, sub_vectors, clip_backend=self.search_clip)
        res = engine.search(text, allow_text_cache=True, accepted_only=True)
        score_map = dict(res["ranked"])
        accepted_ids = res["accepted"]
        if limit is not None:
            accepted_ids = accepted_ids[: max(1, int(limit))]

        candidates = []
        for rank_idx, eid in enumerate(accepted_ids, 1):
            rec = sub_records[eid]
            sc = float(score_map.get(eid, 0.0))
            prefix = "/media/events/" + rec["folder"] + "/"
            candidates.append({
                "id": eid,
                "score": round(min(1.0, sc if sc <= 1.0 else (sc - 1.0)), 4),
                "rank_score": round(sc, 4),
                "best_raw_score": round(min(1.0, sc if sc <= 1.0 else (sc - 1.0)), 4),
                "clip_rank": rank_idx,
                "clip_score": round(sc, 4),
                "match_region": "structured_person" if parsed.route == "person_query" else "structured_object",
                "matched_image_region": "frame",
                "matched_source_image": prefix + rec["best_file"],
                "matched_image": prefix + rec["best_file"],
                "matched_offset": None,
                "matched_evidence_file":rec['best_file'],
                "matched_person":res.get('person_matches',{}).get(eid),
                "matched_roi_box": None,
            })

        hydrated = self.store.ranking_hits(candidates[:20])
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {
            "hits": hydrated,
            "candidate_rows": candidates,
            "candidates": len(sub_records),
            "query": str(text).strip(),
            "filters": dict(
                camera_id=camera_id,
                start_ts=start_ts,
                end_ts=end_ts,
                event_type=event_type,
            ),
            "metric": "structured_hybrid",
            "attributes": [f"{k}={v}" for k, v in parsed.person_attrs.items()]
            + [f"carry={'|'.join(g)}" for g in parsed.carry_items]
            + ([f"category={parsed.category}"] if parsed.category else [])
            + ([f"item={'|'.join(parsed.present_items)}"] if parsed.present_items else []),
            "parsed": res["parsed"],
            "latency_ms": elapsed_ms,
        }

    def close(self):
        self.stop.set()
        with self._stage2_cond:
            self._stage2_cond.notify_all()
        if self._stage1_thread is not None:
            self._stage1_thread.join(timeout=3.0)
        if self._stage2_thread is not None:
            self._stage2_thread.join(timeout=3.0)
        if self.yolo is not None:
            try:
                self.yolo.close()
            except Exception:
                pass
            self.yolo = None
