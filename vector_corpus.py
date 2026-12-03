"""Immutable RAM snapshots of persisted vectors; append normally, rebuild after mutations."""
import threading
import numpy as np


class VectorCorpus:
    def __init__(self,db):
        self.db=db;self.lock=threading.Lock();self.revision=None;self.cursor=0
        self.snapshot=(np.empty((0,512),dtype=np.float32),())
        with db()as con:
            con.executescript('''
                CREATE TABLE IF NOT EXISTS event_vector_clock(singleton INTEGER PRIMARY KEY CHECK(singleton=1),revision INTEGER NOT NULL);
                INSERT OR IGNORE INTO event_vector_clock VALUES(1,0);
                CREATE TRIGGER IF NOT EXISTS vector_historical_insert AFTER INSERT ON evidence
                WHEN EXISTS(SELECT 1 FROM evidence WHERE id>NEW.id)
                BEGIN UPDATE event_vector_clock SET revision=revision+1 WHERE singleton=1; END;
                CREATE TRIGGER IF NOT EXISTS vector_mutation_update AFTER UPDATE OF vec,roi,box,model_crop_file,file,offset,timestamp,event ON evidence
                BEGIN UPDATE event_vector_clock SET revision=revision+1 WHERE singleton=1; END;
                CREATE TRIGGER IF NOT EXISTS vector_mutation_delete AFTER DELETE ON evidence
                BEGIN UPDATE event_vector_clock SET revision=revision+1 WHERE singleton=1; END;
                CREATE TRIGGER IF NOT EXISTS vector_event_update AFTER UPDATE OF folder,camera_id,source_kind ON events
                BEGIN UPDATE event_vector_clock SET revision=revision+1 WHERE singleton=1; END;
            ''')
        self.get()

    def get(self):
        with self.lock:
            with self.db()as db:
                db.execute('BEGIN')
                revision=db.execute('SELECT revision FROM event_vector_clock WHERE singleton=1').fetchone()[0]
                cursor=db.execute('SELECT coalesce(max(id),0)FROM evidence').fetchone()[0]
                rebuild=revision!=self.revision
                if not rebuild and cursor==self.cursor:return self.snapshot
                rows=db.execute('''SELECT e.id event,e.camera_id,e.folder,f.id evidence_id,f.file,f.offset,
                    f.vec,f.roi,f.box,f.model_crop_file FROM events e JOIN evidence f ON e.id=f.event
                    WHERE e.source_kind!='sample' AND f.id>? ORDER BY f.id''',(0 if rebuild else self.cursor,)).fetchall()
            vectors=[];meta=[]
            for row in rows:
                regions=([('motion_roi','vec',row['model_crop_file'])]if row['model_crop_file']
                         else[('frame','vec',row['file']),('motion_roi','roi',row['file'])])
                item={k:row[k]for k in row.keys()if k not in ('vec','roi')}
                for region,column,file in regions:
                    if row[column]is None:continue
                    vector=np.frombuffer(row[column],dtype='<f4')
                    if vector.shape!=(512,):raise ValueError('事件特征无效，请检查索引完整性')
                    vectors.append(vector);meta.append({**item,'region':region,'match_file':file})
            matrix=np.stack(vectors)if vectors else np.empty((0,512),dtype=np.float32)
            if not np.isfinite(matrix).all():raise ValueError('事件特征无效，请检查索引完整性')
            if not rebuild:
                matrix=np.concatenate((self.snapshot[0],matrix));meta=[*self.snapshot[1],*meta]
            matrix.flags.writeable=False
            self.snapshot=(matrix,tuple(meta));self.revision=revision;self.cursor=cursor
            return self.snapshot
