"""One-time, reversible repair of explicit negative attributes in saved VLM text."""
import json
import time

from .indexer import fuse_person_attributes
from .person_features import parse_vlm_person_answer

REVISION='explicit-negative-bool-v1'


def repair_saved_negatives(db_factory):
    with db_factory() as db:
        db.execute('''CREATE TABLE IF NOT EXISTS structured_parser_repairs(
            revision TEXT PRIMARY KEY, applied_at REAL NOT NULL, changed INTEGER NOT NULL)''')
        db.execute('''CREATE TABLE IF NOT EXISTS structured_parser_backup(
            revision TEXT NOT NULL,event_id INTEGER NOT NULL,person_id INTEGER NOT NULL,
            vlm_attrs_json TEXT,fused_json TEXT NOT NULL,PRIMARY KEY(revision,event_id,person_id))''')
        db.execute('BEGIN IMMEDIATE')
        prior=db.execute('SELECT changed FROM structured_parser_repairs WHERE revision=?',(REVISION,)).fetchone()
        if prior:return {'revision':REVISION,'changed':int(prior[0]),'applied_now':False}
        rows=db.execute('''SELECT event_id,person_id,vlm_raw_body,vlm_attrs_json,fused_json,
            clip_attrs_json,spatial_items_json,vlm_carry_checks_json,probe_scores_json
            FROM event_persons WHERE coalesce(vlm_raw_body,'')!='' ''').fetchall()
        changed=0
        for row in rows:
            parsed=parse_vlm_person_answer(row['vlm_raw_body'])
            original=json.loads(row['vlm_attrs_json'] or '{}')
            # Only explicit negative evidence is repaired. Missing/ambiguous
            # fields cannot overwrite an older independent head observation.
            fields=[key for key in ('hat','glasses') if parsed[key] is False and original.get(key) is not False]
            if not fields:continue
            updated={**original,**{key:False for key in fields}}
            fresh=fuse_person_attributes(json.loads(row['clip_attrs_json']),updated,
                json.loads(row['spatial_items_json']),json.loads(row['vlm_carry_checks_json']),
                probe_scores=json.loads(row['probe_scores_json']))
            fused=json.loads(row['fused_json'])
            for key in fields:
                fused[key]=fresh[key];fused[key+'_prob']=fresh[key+'_prob']
            db.execute('INSERT INTO structured_parser_backup VALUES(?,?,?,?,?)',
                       (REVISION,row['event_id'],row['person_id'],row['vlm_attrs_json'],row['fused_json']))
            db.execute('UPDATE event_persons SET vlm_attrs_json=?,fused_json=? WHERE event_id=? AND person_id=?',
                       (json.dumps(updated,ensure_ascii=False),json.dumps(fused,ensure_ascii=False),row['event_id'],row['person_id']))
            changed+=1
        db.execute('INSERT INTO structured_parser_repairs VALUES(?,?,?)',(REVISION,time.time(),changed))
        return {'revision':REVISION,'changed':changed,'applied_now':True}
