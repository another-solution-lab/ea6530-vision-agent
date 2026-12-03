#!/usr/bin/env python3
"""Offline backfill tool: structurally index existing live RTSP events in event_library.sqlite3.

Stage 1 (YOLO26s-640 + Per-Person/Head CLIP-d-extend + 15.7 KiB PA-100K Linear Probe + Spatial Ownership)
runs at ~4 events/sec (~5 min for 1,230 events). Optional --vlm-recent N runs Stage-2 VLM enrichment on
the most recent N events that contain persons or boundary pets/vehicles.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/opt/ea6530-semantic-demo")

from clip_backend import ClipBackend
from event_store import EventStore
from structured_engine.live_service import (
    StructuredIndexService,
    ensure_structured_schema,
    needs_stage2_vlm,
    persist_structured_record,
    resolve_yolo_model_path,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="/opt/ea6530-semantic-demo/data/events-v2")
    ap.add_argument("--clip-dir", default=os.getenv("EA_CLIP_MODEL_DIR", "/opt/ea6530-semantic-demo/models/clip-d-extend-a16w8"))
    ap.add_argument("--limit", type=int, default=0, help="Max events to backfill (0 = all)")
    ap.add_argument("--vlm-recent", type=int, default=40, help="Run Stage-2 VLM enrichment on most recent N pending events")
    ap.add_argument("--force", action="store_true", help="Re-index even if already in event_structured")
    args = ap.parse_args()

    clip = ClipBackend("ea6530-npu", model_dir=args.clip_dir)
    store = EventStore(args.data_dir, clip)
    svc = StructuredIndexService(store, clip, agent_runtime=None)
    # Stop automatic daemon threads since we drive backfill synchronously here
    svc.stop.set()
    try:
        svc._init_models()
        if svc.yolo is None:
            raise RuntimeError(f"YOLO26s unavailable: {svc.yolo_error}")
        with store.db() as db:
            ensure_structured_schema(db)
            if args.force:
                rows = db.execute(
                    "SELECT id FROM events WHERE source_kind!='sample' ORDER BY id DESC"
                ).fetchall()
            else:
                rows = db.execute(
                    """SELECT e.id FROM events e
                       LEFT JOIN event_structured s ON s.event_id=e.id
                       WHERE e.source_kind!='sample' AND s.event_id IS NULL
                       ORDER BY e.id DESC"""
                ).fetchall()
        todo = [int(r[0]) for r in rows]
        if args.limit > 0:
            todo = todo[: args.limit]
        print(f"Stage-1 backfill todo={len(todo)} events (already indexed={svc.indexed_count()})", flush=True)
        t0 = time.monotonic()
        ok = 0
        for idx, eid in enumerate(todo, 1):
            if svc.index_event_stage1(eid):
                ok += 1
            if idx % 50 == 0 or idx == len(todo):
                dt = time.monotonic() - t0
                print(f"[Stage-1] {idx}/{len(todo)} ok={ok} ({dt:.1f}s, {idx/max(dt,0.1):.1f} ev/s)", flush=True)

        if args.vlm_recent > 0:
            with store.db() as db:
                pending = [
                    int(r[0])
                    for r in db.execute(
                        "SELECT event_id FROM event_structured WHERE stage=1 ORDER BY event_id DESC LIMIT ?",
                        (args.vlm_recent,),
                    ).fetchall()
                ]
            if pending:
                from vlm_runtime.runner import VisualRunner
                print(f"Stage-2 VLM enrichment on {len(pending)} recent events...", flush=True)
                vlm = VisualRunner(timeout=150)
                try:
                    # Direct local adapter for _vlm_ask_one
                    class _DirectVlm:
                        def __init__(self, r):
                            self.r = r
                        def ask(self, img, prompt):
                            return (self.r.ask(img, prompt).get("answer") or "").strip()
                    adapter = _DirectVlm(vlm)
                    svc.stop.clear()
                    svc._vlm_ask_one = adapter.ask
                    t1 = time.monotonic()
                    done = 0
                    for idx, eid in enumerate(pending, 1):
                        if svc.enrich_event_stage2(eid):
                            done += 1
                        if idx % 10 == 0 or idx == len(pending):
                            print(f"[Stage-2] {idx}/{len(pending)} enriched={done} ({time.monotonic()-t1:.1f}s)", flush=True)
                finally:
                    vlm.close()
        print("Backfill summary:", json.dumps(svc.status(), ensure_ascii=False), flush=True)
    finally:
        svc.close()
        clip.close()


if __name__ == "__main__":
    main()
