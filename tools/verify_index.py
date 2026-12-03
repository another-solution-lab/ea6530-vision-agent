"""Read-only verification of the event-only SQLite index and its media."""

import argparse
import json
import os
from pathlib import Path
import sqlite3

import numpy as np

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "events-v2"


def verify(folder):
    database = (folder / "event_library.sqlite3").resolve(strict=True)
    media = folder / "media" / "events"
    references = set()
    vectors = 0
    max_error = 0.0
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        integrity = db.execute("PRAGMA quick_check").fetchone()[0]
        fk_errors = db.execute("PRAGMA foreign_key_check").fetchall()
        events = db.execute(
            "SELECT id,folder,camera_name,source_kind FROM events ORDER BY id"
        ).fetchall()
        for event in events:
            root = media / event["folder"]
            references.add(root / "event.mp4")
            evidence = db.execute(
                "SELECT file,vec,roi FROM evidence WHERE event=?", (event["id"],)
            ).fetchall()
            if not evidence:
                raise ValueError("事件库中存在无关键帧记录")
            for frame in evidence:
                references.add(root / frame["file"])
                for raw in (frame["vec"], frame["roi"]):
                    if raw is None:
                        continue
                    vector = np.frombuffer(raw, dtype="<f4")
                    if vector.size != 512 or not np.isfinite(vector).all():
                        raise ValueError("无效的事件向量")
                    max_error = max(abs(float(np.linalg.norm(vector)) - 1), max_error)
                    vectors += 1
    files = {
        p for p in media.rglob("*") if p.is_file() and p.suffix in (".mp4", ".jpg")
    }
    missing = sorted(str(p.relative_to(media)) for p in references - files)
    extra = sorted(str(p.relative_to(media)) for p in files - references)
    result = {
        "database": str(database),
        "events": len(events),
        "vectors": vectors,
        "maximum_l2_norm_error": max_error,
        "jpeg_files": sum(p.suffix == ".jpg" for p in files),
        "event_clips": sum(p.suffix == ".mp4" for p in files),
        "integrity": integrity,
        "foreign_key_errors": len(fk_errors),
        "missing_media": missing,
        "media_without_event": extra,
        "sources": [dict(r) for r in events],
    }
    if missing or extra or fk_errors or integrity != "ok" or max_error > 1e-4:
        raise ValueError(json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data", type=Path, default=Path(os.getenv("EA_EVENT_DATA", DEFAULT_DATA))
    )
    args = ap.parse_args()
    print(json.dumps(verify(args.data.resolve()), ensure_ascii=False, indent=2))
