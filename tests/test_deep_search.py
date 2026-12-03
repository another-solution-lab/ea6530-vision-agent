"""Expanded recall, frozen scope, bounded rounds and soft shared-engine cancellation."""
import contextlib,io,threading,unittest
from unittest.mock import Mock
from search_ranking import SearchRanking

class DeepSearchTests(unittest.TestCase):
 def setUp(self):
  self.store=Mock();self.store.ranking_hits.side_effect=lambda rows:[dict(r,image='/media/events/'+'a'*32+f'/frame-{r["id"]}.jpg')for r in rows]
  self.runtime=Mock();self.log=Mock();self.rank=SearchRanking(self.store,self.runtime,self.log);self.addCleanup(self.rank.close)
  self.calls=[];self.gate=threading.Event();self.gate.set();self.entered=threading.Event();self.addCleanup(self.gate.set)
  def judge(job,hit):
   self.entered.set();self.gate.wait(4);self.calls.append(hit['id']);return (2 if hit['id']in(25,35)else 1 if hit['id']==22 else 0),{'status':'screened'}
  self.rank._judge=judge
 def begin(self,text='背包的人',rows=20):
  return self.rank.register_candidates([dict(id=i)for i in range(1,rows+1)],method='structured_hybrid',text=text,scope={'camera_id':'door','start_ts':100,'end_ts':200})
 def deep(self,source,pool=45):
  ctx=self.rank.deep_context(source['id'],source['batch_end'])
  return ctx.get('existing') or self.rank.deep(source['id'],source['batch_end'],[dict(id=i)for i in range(1,pool+1)],ctx['revision'])
 def finish(self,j):
  future=self.rank.jobs[j['id']].future
  if future:future.result(timeout=5)
  self.rank.pool.submit(lambda:None).result(timeout=5)
  return self.rank.status(j['id'])
 def test_expands_beyond_structured_pool_prefers_unseen_and_only_shows_judged_matches(self):
  source=self.begin();self.assertTrue(source['deep_available']);self.assertEqual(self.calls,[])
  self.gate.clear();job=self.deep(source);self.assertTrue(self.entered.wait(2));self.assertEqual(job['hits'],[])
  self.gate.set();final=self.finish(job)
  self.assertEqual(self.calls,list(range(21,31)));self.assertEqual(final['order'],[25]);self.assertEqual([r['id']for r in final['uncertain_hits']],[22])
  self.assertEqual((final['batch_end'],final['candidate_count'],final['percent']),(10,45,100))
  self.assertTrue(final['deep_search']);self.assertFalse(final['exhausted']);self.assertEqual(final['search_scope'],source['search_scope'])
  self.assertEqual(self.rank.status(source['id'])['order'],list(range(1,21)))
  self.assertEqual(self.deep(source)['id'],job['id']);self.assertEqual(len(self.calls),10)
  final=self.finish(self.rank.more(job['id'],10));self.assertEqual(self.calls,list(range(21,41)));self.assertEqual(final['order'],[25,35])
 def test_event_deduplication_and_seen_events_remain_eligible_after_unseen(self):
  source=self.begin(rows=2);ctx=self.rank.deep_context(source['id'],2)
  job=self.rank.deep(source['id'],2,[{'id':i}for i in [1,2,3,3,4]],ctx['revision']);final=self.finish(job)
  self.assertEqual(self.calls,[3,4,1,2]);self.assertEqual(final['candidate_count'],4);self.assertTrue(final['exhausted'])
 def test_empty_fast_results_still_offer_deep_search_and_image_or_stale_requests_are_rejected(self):
  empty=self.begin(rows=0);self.assertTrue(empty['deep_available']);self.finish(self.deep(empty,2));self.assertEqual(self.calls,[1,2])
  image=self.begin(text='');self.assertFalse(image['deep_available'])
  with self.assertRaises(ValueError):self.rank.deep_context(image['id'],20)
  source=self.begin()
  for value in (True,19,None):
   with self.assertRaises(ValueError):self.rank.deep_context(source['id'],value)
 def test_empty_scope_finishes_without_calling_a_model(self):
  source=self.begin(rows=0);final=self.finish(self.deep(source,pool=0))
  self.assertTrue(final['exhausted']);self.assertEqual(final['screened_count'],0);self.assertEqual(self.calls,[])
 def test_cancellation_during_recall_prevents_late_hidden_launch(self):
  source=self.begin();ctx=self.rank.deep_context(source['id'],20);self.rank.cancel_deep_source(source['id'])
  with self.assertRaises(RuntimeError):self.rank.deep(source['id'],20,[dict(id=25)],ctx['revision'])
  self.assertEqual(self.calls,[])
 def test_single_model_admission_also_applies_to_continuation_and_resume(self):
  source=self.begin();done=self.finish(self.deep(source));self.entered.clear();self.gate.clear()
  other=self.deep(self.begin('猫'));self.assertTrue(self.entered.wait(2))
  with self.assertRaises(RuntimeError):self.rank.more(done['id'],10)
  self.rank.pause(other['id'])
  with self.assertRaises(RuntimeError):self.deep(self.begin('车'))
  self.gate.set();self.finish(other)
 def test_pause_and_resume_preserve_done_events_without_rescanning_or_killing_native_request(self):
  source=self.begin();self.finish(self.deep(source));self.entered.clear();self.gate.clear()
  job=self.rank.more(self.rank.status(source['id'])['deep_id'],10);self.assertTrue(self.entered.wait(2))
  paused=self.rank.pause(job['id']);self.assertEqual(paused['state'],'paused');self.assertFalse(paused['resume_ready'])
  with self.assertRaises(RuntimeError):self.rank.more(job['id'],20)
  self.gate.set();self.finish(job);before=self.calls.copy()
  final=self.finish(self.rank.more(job['id'],20));self.assertEqual(final['screened_count'],20)
  # The in-flight, uncommitted event can be retried; committed first-round events never repeat.
  self.assertEqual(self.calls[:10],list(range(21,31)));self.assertEqual(self.calls[11:],list(range(31,41)))
  self.assertEqual(before[-1],31)
 def test_source_original_query_and_scope_survive_later_queries(self):
  source=self.begin('穿蓝色上衣的人');self.begin('猫');final=self.finish(self.deep(source))
  self.assertEqual(final['search_query'],'穿蓝色上衣的人');self.assertEqual(final['search_scope']['camera_id'],'door')
 def test_resolved_scope_and_visual_intent_do_not_change_original_quick_results(self):
  from deep_query import compile_intent
  source=self.begin('找昨天背包的人');ctx=self.rank.deep_context(source['id'],20)
  job=self.rank.deep(source['id'],20,[],ctx['revision'],intent=compile_intent(source['search_query'],visual='背包的人'),scope={'camera_id':'door','start_ts':120,'end_ts':150})
  final=self.finish(job)
  self.assertEqual(final['search_query'],'找昨天背包的人');self.assertEqual(final['search_scope']['start_ts'],120)
  self.assertEqual(self.rank.jobs[job['id']].intent.visual,'背包的人')
  self.assertEqual(self.rank.status(source['id'])['search_scope']['start_ts'],100)

class NativeEvidenceTests(unittest.TestCase):
 def test_second_original_frame_only_for_uncertainty_and_provenance_kept(self):
  store=Mock();store.ranking_hits.side_effect=lambda rows:[dict(r,image='/media/events/'+'a'*32+'/frame-1.jpg',media_start_offset=2)for r in rows]
  store.open_media_file.side_effect=lambda folder,name:io.BytesIO(name.encode())
  calls=[]
  class Runner:
   @contextlib.contextmanager
   def resident_image(self):yield True
   def ask(self,raw,prompt,cancelled):
    calls.append(raw);self_test.assertFalse(cancelled())
    return dict(answer='D' if raw==b'frame-1.jpg'else 'A',model='native-test',native_pid=123,executed=True,inference_ms=22)
  self_test=self;runtime=Mock();runtime.ranking_cancelled.return_value=False
  @contextlib.contextmanager
  def lease(cancelled):yield Runner()
  runtime.ranking_model.side_effect=lease;log=Mock();rank=SearchRanking(store,runtime,log);self.addCleanup(rank.close)
  source=rank.register_candidates([],method='structured_hybrid',text='猫');ctx=rank.deep_context(source['id'],0)
  frames=[dict(image='/media/events/'+'a'*32+f'/frame-{i}.jpg',offset=2*i)for i in(1,2,3)]
  job=rank.deep(source['id'],0,[dict(id=1,deep_frames=frames)],ctx['revision']);rank.jobs[job['id']].future.result(5)
  rank.pool.submit(lambda:None).result(5);final=rank.status(job['id'])
  self.assertEqual(calls,[b'frame-1.jpg',b'frame-2.jpg']);self.assertEqual(final['image_calls'],2)
  self.assertEqual(final['hits'][0]['matched_image'],frames[1]['image']);self.assertEqual(final['hits'][0]['matched_seek'],2)
  self.assertEqual(log.record.call_args.kwargs['results'][0]['calls'][0]['native_pid'],123)
 def test_compact_decisions_reject_conflicting_or_speculative_text(self):
  from search_match import prepare_deep_query,_grade,_Unparsed
  ctx=prepare_deep_query('穿蓝色上衣且背包的人');self.assertIn('同一目标',ctx.prompt)
  for answer,grade in [('A',2),('答案：A。',2),('B否',0),('C',1),('不确定',1)]:self.assertEqual(_grade(answer,ctx),grade)
  for answer in ['A不符合','A明确符合；B部分符合；C不符','根据图片，我认为可能是A','2']:
   with self.assertRaises(_Unparsed):_grade(answer,ctx)
