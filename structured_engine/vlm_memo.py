"""Reuse only identical image/prompt/model results, including after interrupted jobs."""
import hashlib
import json
from pathlib import Path
import time


def model_identity(folder):
    folder=Path(folder).resolve()
    config=(folder/'engine_strip.json').read_bytes()
    stat=(folder/json.loads(config)['alm_file']).stat()
    # ctime/inode invalidate edits even when a copy preserves mtime.
    identity=[str(folder),config.hex(),stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,
              hashlib.sha256((Path(__file__).parents[1]/'vlm_runtime'/'contract.py').read_bytes()).hexdigest()]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


class VlmMemo:
    def __init__(self,db):
        self.db=db
        with db()as conn:
            conn.execute('''CREATE TABLE IF NOT EXISTS structured_vlm_memo(
                key TEXT PRIMARY KEY, proof TEXT NOT NULL, touched REAL NOT NULL)''')

    @staticmethod
    def key(image,prompt,model):
        h=hashlib.sha256()
        for value in (model.encode(),prompt.encode(),bytes(image)):
            h.update(len(value).to_bytes(8,'little'));h.update(value)
        return h.hexdigest()

    def get(self,key):
        with self.db()as db:
            row=db.execute('SELECT proof FROM structured_vlm_memo WHERE key=?',(key,)).fetchone()
            if row is None:return None
            db.execute('UPDATE structured_vlm_memo SET touched=? WHERE key=?',(time.time(),key))
        return json.loads(row[0])

    def put(self,key,response):
        if response.get('executed')is not True or not str(response.get('answer')or'').strip():return False
        proof={k:response.get(k)for k in ('answer','model','native_pid','inference_ms','executed')}
        with self.db()as db:
            db.execute('INSERT OR REPLACE INTO structured_vlm_memo VALUES(?,?,?)',(key,json.dumps(proof,ensure_ascii=False),time.time()))
            db.execute('DELETE FROM structured_vlm_memo WHERE key IN (SELECT key FROM structured_vlm_memo ORDER BY touched DESC LIMIT -1 OFFSET 4096)')
        return True
