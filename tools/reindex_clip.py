"""Re-encode a stopped event library into a separate SQLite file for model cutover."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clip_backend import ClipBackend
from event_description import VERSION, anchors_for
from event_detector import _crop_jpeg, image_vector
from event_store import EventStore, _unit
from event_storage import open_evidence


def reindex(data, output, model_dir):
    data, output = Path(data).resolve(), Path(output).resolve()
    source = data / "event_library.sqlite3"
    if output == source or output.exists():
        raise ValueError("请使用尚不存在的独立数据库路径。")
    if subprocess.run(["systemctl", "is-active", "--quiet", "ea6530-semantic-demo"],
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        raise RuntimeError("请先停止 Demo 服务，再迁移事件向量。")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".clip-reindex-", dir=output.parent) as temporary:
        staging = Path(temporary) / "events.sqlite3"
        report = _reindex_database(data, staging, model_dir)
        # A same-filesystem link publishes the complete database and refuses to
        # overwrite a file created by another operator during the reindex.
        os.link(staging, output)
    report["database"] = str(output)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


def _reindex_database(data, output, model_dir):
    source = data / "event_library.sqlite3"
    started = time.monotonic()
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as original:
        with closing(sqlite3.connect(output)) as destination:
            original.backup(destination)
    store = EventStore.__new__(EventStore)
    store.data, store.media, store.dbfile = data, data / "media/events", output
    clip = ClipBackend(backend="ea6530-npu", model_dir=model_dir)
    store.clip = clip
    count = 0
    try:
        store._description_anchors = anchors_for(clip)
        if store._description_anchors is None:
            raise RuntimeError("新模型的描述锚点尚未生成。")
        with store.db() as db:
            rows = db.execute("""SELECT f.*,e.folder,r.path root_path,r.token root_token
                FROM evidence f JOIN events e ON e.id=f.event JOIN event_media_roots r
                ON r.id=COALESCE(e.media_root_id,(SELECT id FROM event_media_roots WHERE path=?))
                ORDER BY f.id""", (str(store.media),)).fetchall()
            if len(rows) != db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]:
                raise RuntimeError("有证据图未找到已登记的存储位置。")
        updates = []
        for row in rows:
            root = dict(path=row["root_path"], token=row["root_token"])
            with open_evidence(root, row["folder"], row["model_crop_file"] or row["file"]) as handle:
                jpeg = handle.read()
            vector = _unit(image_vector(clip, jpeg)).tobytes()
            roi = None
            if row["roi"] is not None:
                if row["model_crop_file"]:
                    roi = vector
                else:
                    crop, _ = _crop_jpeg(jpeg, json.loads(row["box"]))
                    roi = _unit(image_vector(clip, crop or jpeg)).tobytes()
            updates.append((vector, roi, row["id"]))
            count += 1
            if count % 100 == 0 or count == len(rows):
                with store.db() as db:
                    db.executemany("UPDATE evidence SET vec=?,roi=? WHERE id=?", updates)
                updates.clear()
                print(json.dumps({"encoded": count, "total": len(rows),
                                  "seconds": round(time.monotonic() - started, 2)}), flush=True)
        with store.db() as db:
            ids = [r[0] for r in db.execute("SELECT id FROM events")]
            for event_id in ids:
                evidence = [dict(offset=f["offset"], vector=f["vec"], roi_vector=f["roi"],
                                 model_crop=f["model_crop_file"], roi_box=json.loads(f["box"] or "null"),
                                 scores=json.loads(f["scores"]))
                            for f in db.execute("SELECT * FROM evidence WHERE event=? ORDER BY offset", (event_id,))]
                store._save_description(db, event_id, evidence)
            db.execute("CREATE TABLE IF NOT EXISTS event_embedding_profile (singleton INTEGER PRIMARY KEY CHECK(singleton=1), model_id TEXT NOT NULL, updated_at REAL NOT NULL)")
            db.execute("INSERT OR REPLACE INTO event_embedding_profile VALUES(1,?,?)", (clip.model_id, time.time()))
            db.execute("UPDATE event_description_progress SET next_id=0 WHERE version=?", (VERSION,))
            if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise RuntimeError("重新编码后的数据库完整性检查失败。")
        with sqlite3.connect(output) as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db.execute("PRAGMA journal_mode=DELETE")
        report = dict(model=clip.model_id, evidence=count, events=len(ids),
                      seconds=round(time.monotonic() - started, 2), database=str(output))
        return report
    finally:
        clip.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    reindex(args.data, args.output, args.model_dir)
