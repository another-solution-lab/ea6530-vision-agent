from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from structured_engine.vlm_memo import VlmMemo,model_identity


class MemoTests(unittest.TestCase):
    def setUp(self):
        self.tmp=self.enterContext(tempfile.TemporaryDirectory());self.root=Path(self.tmp)
        @contextmanager
        def db():
            con=sqlite3.connect(self.root/'memo.sqlite')
            try:
                with con:yield con
            finally:con.close()
        self.db=db;self.memo=VlmMemo(db)

    def test_only_exact_inputs_reuse_native_proof_across_restart(self):
        key=self.memo.key(b'crop-one','上衣颜色','model-one')
        proof={'executed':True,'answer':'上衣=黑色','model':'native-model','native_pid':88}
        self.assertTrue(self.memo.put(key,proof))
        self.assertEqual(VlmMemo(self.db).get(key)['native_pid'],88)
        for args in ((b'crop-two','上衣颜色','model-one'),(b'crop-one','帽子','model-one'),(b'crop-one','上衣颜色','model-two')):
            self.assertIsNone(self.memo.get(self.memo.key(*args)))
        self.assertFalse(self.memo.put('failed',{'executed':False,'answer':'猜测'}))
        self.assertIsNone(self.memo.get('failed'))

    def test_weight_edits_and_config_changes_invalidate_identity(self):
        (self.root/'engine_strip.json').write_text(json.dumps({'alm_file':'weights.alm'}))
        model=self.root/'weights.alm';model.write_bytes(b'aaaa')
        first=model_identity(self.root);model.write_bytes(b'bbbb')
        self.assertNotEqual(first,model_identity(self.root))
        second=model_identity(self.root)
        (self.root/'engine_strip.json').write_text(json.dumps({'alm_file':'weights.alm','variant':'new'}))
        self.assertNotEqual(second,model_identity(self.root))


if __name__=='__main__':unittest.main()
