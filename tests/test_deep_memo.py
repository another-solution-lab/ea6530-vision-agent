import contextlib,io,sqlite3,tempfile,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from search_ranking import SearchRanking
from activity_log import ActivityLog
from structured_engine.vlm_memo import VlmMemo

class ExactDeepMemoTests(unittest.TestCase):
 def setUp(self):
  tmp=self.enterContext(tempfile.TemporaryDirectory());file=Path(tmp)/'memo.sqlite'
  @contextlib.contextmanager
  def db():
   con=sqlite3.connect(file);con.row_factory=sqlite3.Row
   try:
    with con:yield con
   finally:con.close()
  self.memo=VlmMemo(db);self.store=Mock();self.raw=b'one immutable image';self.calls=[];self.entered=threading.Event();self.release=threading.Event();self.release.set();self.addCleanup(self.release.set)
  self.store.open_media_file.side_effect=lambda *a:io.BytesIO(self.raw)
  self.store.ranking_hits.side_effect=lambda rows:[dict(r,image='/media/events/'+'a'*32+'/frame-1.jpg')for r in rows]
  parent=self
  class Runner:
   model_dir='/test-model'
   @contextlib.contextmanager
   def resident_image(self):yield True
   def ask(self,raw,prompt,cancelled):
    parent.calls.append((raw,prompt));parent.entered.set();parent.release.wait(3);parent.assertFalse(cancelled())
    return dict(answer='A',model='fixture',native_pid=77,executed=True,inference_ms=100)
  @contextlib.contextmanager
  def lease(cancelled):yield Runner()
  runtime=Mock();runtime.runner=Runner();runtime.ranking_model.side_effect=lease;runtime.ranking_cancelled.return_value=False
  self.log=ActivityLog(Path(tmp));self.addCleanup(self.log.writer.close)
  self.rank=SearchRanking(self.store,runtime,activity=self.log,memo=self.memo);self.addCleanup(self.rank.close)
  self.identity=self.enterContext(patch('search_ranking.model_identity',return_value='version1'))
 def start(self,text='猫'):
  s=self.rank.register_candidates([{'id':1}],method='clip_similarity',text=text);c=self.rank.deep_context(s['id'],1)
  return self.rank.deep(s['id'],1,[{'id':1}],c['revision'])
 def finish(self,j):
  self.rank.jobs[j['id']].future.result(4);self.rank.pool.submit(lambda:None).result(4);return self.rank.status(j['id'])
 def test_reuses_identical_evidence_only_and_reports_no_new_native_execution(self):
  first=self.finish(self.start());self.assertEqual(first['image_calls'],1)
  second=self.finish(self.start());self.assertEqual(second['image_calls'],0);self.assertEqual(second['cache_hits'],1);self.assertEqual(len(self.calls),1)
  self.finish(self.start('狗'));self.assertEqual(len(self.calls),2)
  self.identity.return_value='version2';self.finish(self.start());self.assertEqual(len(self.calls),3)
  self.raw=b'a changed image';self.finish(self.start());self.assertEqual(len(self.calls),4)
 def test_pause_allows_sdk_to_finish_and_reuses_that_answer_on_resume(self):
  self.release.clear();j=self.start();self.assertTrue(self.entered.wait(2));self.rank.pause(j['id']);self.release.set();self.finish(j)
  done=self.finish(self.rank.more(j['id'],1));self.assertEqual(done['accepted_count'],1);self.assertEqual(len(self.calls),1);self.assertEqual(done['cache_hits'],1)
