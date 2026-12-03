"""Compare bounded matrix batches with a scalar cosine oracle across saved ROIs and filters."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
from event_store import EventStore,_unit


class VectorBatchTests(unittest.TestCase):
    def test_batched_math_preserves_the_winning_frame_roi_order_and_time_filter(self):
        tmp=self.enterContext(tempfile.TemporaryDirectory());rng=np.random.default_rng(51)
        query=_unit(rng.normal(size=512));store=EventStore(Path(tmp),SimpleNamespace(text=lambda _:query))
        with store.db()as db:
            for i in range(1,521):
                db.execute('''INSERT INTO events(id,folder,camera_id,camera_name,source_kind,start,end,peak,
                    start_offset,end_offset,peak_offset,state,reason,scores,thresholds,peak_file,event_type)
                    VALUES(?,?,?,?,?,?,?,?,0,1,0,'recorded','test','{}','{}','frame-1.jpg','motion')''',
                    (i,f'{i:032x}','a'if i%2 else'b','test','sample'if i%100==0 else'rtsp',i,i+1,i))
                for n in (1,2):
                    vec=_unit(rng.normal(size=512)).tobytes();roi=_unit(rng.normal(size=512)).tobytes()if i%4==0 else None
                    crop='crop.jpg'if n==2 and i%3==0 else None
                    db.execute("INSERT INTO evidence(event,file,timestamp,offset,vec,roi,box,scores,model_crop_file)VALUES(?,?,?,?,?,?,?,'{}',?)",
                               (i,f'frame-{n}.jpg',i+n-1,n-1,vec,roi,'[0.1,0.1,0.8,0.9]',crop))
        for filters in ({},{'camera_id':'a'},{'start_ts':300,'end_ts':350}):
            result=store.search_candidates(text='generic query',**filters)
            where,params=store._filters(filters.get('camera_id',''),filters.get('start_ts'),filters.get('end_ts'),None)
            if 'start_ts'in filters:where+=' AND f.timestamp>=?';params.append(filters['start_ts'])
            if 'end_ts'in filters:where+=' AND f.timestamp<?';params.append(filters['end_ts'])
            expected={}
            with store.db()as db:
                for row in db.execute('SELECT e.id,e.folder,f.* FROM events e JOIN evidence f ON e.id=f.event WHERE '+where,params):
                    regions=[('vec',row['model_crop_file'])]if row['model_crop_file']else[('vec',row['file']),('roi',row['file'])]
                    for column,file in regions:
                        if row[column]is None:continue
                        score=float(np.frombuffer(row[column],dtype='<f4')@query);eid=row['event']
                        if eid not in expected or score>expected[eid]['score']:
                            expected[eid]={'id':eid,'score':score,'image':f"/media/events/{row['folder']}/{file}",'offset':row['offset']}
            oracle=sorted(expected.values(),key=lambda x:(x['score'],x['id']),reverse=True)
            self.assertEqual([r['id']for r in result['hits']],[r['id']for r in oracle])
            for actual,want in zip(result['hits'],oracle):
                self.assertAlmostEqual(actual['score'],want['score'],places=6)
                self.assertEqual(actual['matched_image'],want['image']);self.assertEqual(actual['matched_offset'],want['offset'])


if __name__=='__main__':unittest.main()
