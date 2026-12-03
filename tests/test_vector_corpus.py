from contextlib import contextmanager
from pathlib import Path
import sqlite3
import tempfile
import unittest
import numpy as np
from vector_corpus import VectorCorpus


class CorpusTests(unittest.TestCase):
    def test_snapshots_track_appends_historical_inserts_edits_deletes_and_visibility(self):
        tmp=self.enterContext(tempfile.TemporaryDirectory());path=Path(tmp)/'index.sqlite'
        @contextmanager
        def db():
            con=sqlite3.connect(path);con.row_factory=sqlite3.Row
            try:
                with con:yield con
            finally:con.close()
        with db()as con:
            con.executescript('''CREATE TABLE events(id INTEGER PRIMARY KEY,camera_id TEXT,folder TEXT,source_kind TEXT);
                CREATE TABLE evidence(id INTEGER PRIMARY KEY,event INTEGER,file TEXT,offset REAL,timestamp REAL,vec BLOB,roi BLOB,box TEXT,model_crop_file TEXT);
                INSERT INTO events VALUES(1,'front','folder','rtsp');''')
        corpus=VectorCorpus(db)
        def insert(i,component):
            vec=np.zeros(512,dtype='<f4');vec[component]=1
            with db()as con:con.execute("INSERT INTO evidence VALUES(?,1,?,0,100,?,NULL,'null',NULL)",(i,str(i)+'.jpg',vec.tobytes()))
        insert(1,0);old=corpus.get();self.assertEqual(old[0].shape,(1,512));self.assertFalse(old[0].flags.writeable)
        insert(3,1);self.assertEqual(corpus.get()[0].shape,(2,512));self.assertEqual(old[0].shape,(1,512))
        insert(2,2);self.assertEqual([m['evidence_id']for m in corpus.get()[1]],[1,2,3])
        with db()as con:con.execute('UPDATE evidence SET vec=? WHERE id=1',(np.eye(1,512,3,dtype='<f4')[0].tobytes(),))
        self.assertEqual(float(corpus.get()[0][0,3]),1)
        with db()as con:con.execute('DELETE FROM evidence WHERE id=2')
        self.assertEqual([m['evidence_id']for m in corpus.get()[1]],[1,3])
        with db()as con:con.execute("UPDATE events SET source_kind='sample' WHERE id=1")
        self.assertEqual(len(corpus.get()[1]),0)
        with db()as con:con.execute("UPDATE events SET source_kind='rtsp',folder='new' WHERE id=1")
        self.assertTrue(all(m['folder']=='new'for m in corpus.get()[1]))


if __name__=='__main__':unittest.main()
