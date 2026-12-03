from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sqlite3
import tempfile
import unittest

import numpy as np

import quick_parcel_order as qp


class ParcelPriorityTests(unittest.TestCase):
    def setUp(self):
        self.dbc = sqlite3.connect(":memory:")
        self.addCleanup(self.dbc.close)
        self.dbc.executescript("""CREATE TABLE events(id,folder,source_kind);
            CREATE TABLE evidence(event,file,model_crop_file,vec,roi);""")
        self.bank = np.zeros((6,512), dtype="<f4")
        self.bank[:,:6] = np.eye(6)
        self.rows = []
        self.clip = SimpleNamespace(model_id=qp.MODEL_ID, backend="ea6530-npu")
        for rank, bucket in enumerate([4, 3, 1, 5],1):
            folder=f"{131+rank:032x}"; eid=1000-rank
            self.dbc.execute("INSERT INTO events VALUES(?,?,?)",(eid,folder,"rtsp"))
            vec=np.zeros(512,dtype="<f4");vec[bucket]=1
            crop="crop-2.jpg" if rank==3 else None
            self.dbc.execute("INSERT INTO evidence VALUES(?,?,?,?,?)",
                              (eid,"frame-2.jpg",crop,vec.tobytes(),self.bank[1].tobytes()))
            self.rows.append(dict(clip_rank=rank,event_id=eid,
                                  image=f"/media/events/{folder}/{crop or 'frame-2.jpg'}"))

    @contextmanager
    def db(self):
        yield self.dbc

    def test_first_original_then_contrast_on_exact_view_including_stored_crop(self):
        with patch.object(qp,"_model_bank",return_value=self.bank):
            for query in ["拿箱子的人","找手里抱着纸盒的人"]:
                self.assertEqual(qp.prioritize_parcel_candidates(query,self.rows,self),[1,3,2,4])
            self.assertEqual(qp.prioritize_parcel_candidates("拿箱子的人",self.rows[1:],self),[2,3,4])
            self.rows[2]["image"]=self.rows[2]["image"].replace("crop-2","frame-2")
            self.assertEqual(qp.prioritize_parcel_candidates("拿箱子的人",self.rows,self),[1,2,3,4])

    def test_other_queries_incompatible_model_or_unavailable_vector_keep_original(self):
        with patch.object(qp,"_model_bank",side_effect=AssertionError):
            for query in ["不是拿箱子的人","穿蓝色衣服背着斜挎包的人","红衣拿纸箱的人"]:
                self.assertEqual(qp.prioritize_parcel_candidates(query,self.rows,self),[1,2,3,4])
        self.clip.model_id="another"
        self.assertEqual(qp.prioritize_parcel_candidates("拿箱子的人",self.rows,self),[1,2,3,4])
        with patch.object(qp,"_model_bank",return_value=self.bank):
            self.dbc.execute("UPDATE evidence SET vec=? WHERE event=?",(b"short",self.rows[2]["event_id"]))
            self.assertEqual(qp.prioritize_parcel_candidates("拿箱子的人",self.rows,self),[1,2,3,4])

    def test_bank_requires_exact_deployment_manifest_and_asset_hash(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ",{"CLIP_MODEL_DIR":tmp}):
            manifest=Path(tmp)/"CNCLIP.sha256"
            manifest.write_text("\n".join(f"{h}  {name}" for name,h in qp.MODEL_HASHES.items()))
            self.assertEqual(qp._model_bank(self.clip).shape,(6,512))
            manifest.write_text(manifest.read_text().replace("e769","e000"))
            self.assertIsNone(qp._model_bank(self.clip))
            self.assertIsNone(qp._bank(manifest,("bad",)))


if __name__ == "__main__":
    unittest.main()
