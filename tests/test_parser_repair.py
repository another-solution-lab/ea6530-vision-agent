import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from event_store import EventStore
from structured_engine.live_service import ensure_structured_schema
from structured_engine.parser_repair import repair_saved_negatives,REVISION
from test_event_storage import sample,MP4


class ParserRepairTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.store=EventStore(Path(temp.name),None)
        self.eid=self.store.save_event('cam',sample(1),MP4)
        with self.store.db() as db:ensure_structured_schema(db)

    def insert(self,pid=1,clip=None):
        old={'upper':'black','hat':None,'glasses':None,'carrying':['backpack']}
        fused={'upper':'black','upper_probs':{'black':.9},'hat':True,'hat_prob':.6251,'glasses':True,'glasses_prob':.8,'carry_probs':{'backpack':.7}}
        with self.store.db() as db:
            db.execute('INSERT INTO event_persons VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (self.eid,pid,'[0,0,100,200]',.9,.1,clip or json.dumps({'hat_margin':-.0573,'glasses_margin':0}),
                 json.dumps({'hat':.8508,'glasses':.8}),json.dumps(old),
                 '黑色；灰色；无帽子；无眼镜；男性；青年；无','{}','{}',json.dumps(fused),b'vec',b'head'))
        return old,fused

    def test_saved_explicit_negatives_repair_without_touching_other_fields_or_raw_proof(self):
        old,fused=self.insert();r=repair_saved_negatives(self.store.db)
        self.assertEqual(r['changed'],1)
        with self.store.db() as db:
            row=db.execute('SELECT * FROM event_persons').fetchone()
            backup=db.execute('SELECT * FROM structured_parser_backup').fetchone()
        updated=json.loads(row['vlm_attrs_json']);after=json.loads(row['fused_json'])
        self.assertIs(updated['hat'],False);self.assertIs(updated['glasses'],False)
        self.assertLess(after['hat_prob'],.5)
        self.assertEqual(updated['carrying'],old['carrying'])
        self.assertEqual(after['upper_probs'],fused['upper_probs'])
        self.assertEqual(after['carry_probs'],fused['carry_probs'])
        self.assertEqual(row['body_vec'],b'vec')
        self.assertIn('无帽子',row['vlm_raw_body'])
        self.assertEqual(json.loads(backup['vlm_attrs_json']),old)
        self.assertEqual(json.loads(backup['fused_json']),fused)
        self.assertFalse(repair_saved_negatives(self.store.db)['applied_now'])
        with self.store.db() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM structured_parser_backup').fetchone()[0],1)

    def test_invalid_row_rolls_back_entire_repair_instead_of_half_migrating(self):
        old,fused=self.insert();self.insert(2,clip='invalid JSON')
        with self.assertRaises(json.JSONDecodeError):repair_saved_negatives(self.store.db)
        with self.store.db() as db:
            self.assertEqual(json.loads(db.execute('SELECT fused_json FROM event_persons WHERE person_id=1').fetchone()[0]),fused)
            self.assertEqual(db.execute('SELECT count(*) FROM structured_parser_backup').fetchone()[0],0)
            self.assertIsNone(db.execute('SELECT 1 FROM structured_parser_repairs WHERE revision=?',(REVISION,)).fetchone())
