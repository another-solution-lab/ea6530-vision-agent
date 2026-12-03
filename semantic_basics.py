"""Fixed visual concepts evaluated against each existing CN-CLIP image vector."""
import json

import numpy as np


# The first two prompts and demo thresholds are shared with the preinstalled alerts.
CONCEPTS = (
    {"id": "indoor_person", "label": "室内有人", "prompt": "室内有一个人", "threshold": 0.155},
    {"id": "person_with_box", "label": "疑似手持纸箱", "prompt": "有人手里拿着纸箱", "threshold": 0.22},
    {"id": "empty_scene", "label": "疑似无人场景", "prompt": "无人空场景", "threshold": 0.20,
     "exclude_if_matched": ["indoor_person", "person_with_box"]},
    {"id": "box_on_ground", "label": "门口地面纸箱", "prompt": "门口地上放着一个纸箱", "threshold": 0.25},
)


class BasicSemantics:
    def __init__(self, encode_text):
        self.vectors = np.stack([encode_text(c["prompt"]) for c in CONCEPTS])

    def classify(self, vector):
        values = self.vectors @ vector
        scores = {c["prompt"]: float(score) for c, score in zip(CONCEPTS, values)}
        matches = [{"id": c["id"], "label": c["label"], "score": scores[c["prompt"]],
                    "threshold": c["threshold"]} for c in CONCEPTS
                   if scores[c["prompt"]] >= c["threshold"]]
        hits = {match["id"] for match in matches}
        excluded = {c["id"] for c in CONCEPTS if hits.intersection(c.get("exclude_if_matched", ()))}
        matches = [match for match in matches if match["id"] not in excluded]
        matches.sort(key=lambda match: match["score"], reverse=True)
        return scores, matches

    @staticmethod
    def fields(matches):
        primary = matches[0]["label"] if matches else "无基础标签达阈值"
        return primary, json.dumps(matches, ensure_ascii=False, separators=(",", ":"))

    def backfill(self, db):
        # Existing frame vectors are already unit-normalized. Preserve unavailable
        # vectors as NULL so callers can distinguish unscored from zero matches.
        catalog = json.dumps(CONCEPTS, ensure_ascii=False, separators=(",", ":"))
        db.execute("CREATE TABLE IF NOT EXISTS basic_catalog(version INTEGER PRIMARY KEY, definition TEXT)")
        current = db.execute("SELECT definition FROM basic_catalog WHERE version=1").fetchone()
        if current is None or current[0] != catalog:
            db.execute("UPDATE frames SET basic_labels=NULL WHERE basic_labels IS NOT NULL")
            db.execute("INSERT OR REPLACE INTO basic_catalog(version,definition) VALUES(1,?)", (catalog,))
            db.commit()
        last_id = -1
        while True:
            rows = db.execute("SELECT id,vec FROM frames WHERE basic_labels IS NULL "
                              "AND id>? ORDER BY id LIMIT 256", (last_id,)).fetchall()
            if not rows:
                return
            updates = []
            for frame_id, raw in rows:
                if raw is None or len(raw) != 512 * 4:
                    continue
                vector = np.frombuffer(raw, dtype="<f4")
                if not np.isfinite(vector).all() or not np.any(vector):
                    continue
                _, matches = self.classify(vector)
                updates.append((*self.fields(matches), frame_id))
            db.executemany("UPDATE frames SET tag=?,basic_labels=? WHERE id=? AND basic_labels IS NULL",
                           updates)
            db.commit()
            last_id = rows[-1][0]
