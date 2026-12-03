from contextlib import contextmanager
from concurrent.futures import Future
import io
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np
from PIL import Image,ImageDraw

from detection_rules import compile_rule
from live_rules import LiveRuleSession,LiveVerifier,LocalTracks,parcel_answer,trusted_attributes,presence_answer,vehicle_answer


def detection(label='person',x=.1):
    return dict(label=label,score=.9,rel_area=.12,bbox=[x*200,20,x*200+60,160],norm_bbox=[x,.1,x+.3,.8])


class LiveRuleTests(unittest.TestCase):
    def test_transition_baseline_gets_one_prompt_clear_followup_at_full_load(self):
        im=Image.new('RGB',(200,200),'white');ImageDraw.Draw(im).rectangle((0,0,100,200),fill='navy')
        jpeg=io.BytesIO();im.save(jpeg,format='JPEG')
        yolo=Mock();yolo.detect.return_value=([],200,200)
        shared=SimpleNamespace(yolo=yolo,prober=Mock(),linear_probe=Mock())
        session=LiveRuleSession(compile_rule('有人送快递进来提醒我'),shared,Mock(),Mock(),camera='cam',generation=0,alive=lambda:True)
        for offset in (0,1,2):session.observe(jpeg.getvalue(),{'offset':offset,'timestamp':100+offset,'task_interval_seconds':2})
        self.assertTrue(session.state.armed)
        self.assertEqual(yolo.detect.call_count,2)
        session.observe(jpeg.getvalue(),{'offset':3,'timestamp':103,'task_interval_seconds':2})
        self.assertEqual(yolo.detect.call_count,3)

    def test_one_admitted_parcel_can_claim_a_prompt_followup_sample(self):
        jpeg=io.BytesIO();Image.new('RGB',(200,200),'white').save(jpeg,format='JPEG')
        yolo=Mock();yolo.detect.return_value=([],200,200)
        shared=SimpleNamespace(yolo=yolo,prober=Mock(),linear_probe=Mock())
        session=LiveRuleSession(compile_rule('有人送快递进来提醒我'),shared,Mock(),Mock(),camera='cam',generation=0,alive=lambda:True)
        session.last_offset=0;session.parcel_jobs={1:[{'offset':0}]}
        session.observe(jpeg.getvalue(),{'offset':1,'timestamp':101,'task_interval_seconds':2})
        self.assertEqual(yolo.detect.call_count,1)

    def test_native_short_answer_variants_preserve_negation_and_unknown(self):
        self.assertIs(parcel_answer('A是。'),True)
        self.assertIsNone(parcel_answer('A是；B空手；C不清楚'))
        self.assertIs(parcel_answer('B空手、普通包或物品在旁；'),False)
        self.assertEqual(vehicle_answer('这是燃油摩托车。'),'motor_vehicle')
        self.assertIsNone(vehicle_answer('不是电动自行车，也无法确定是不是燃油摩托车'))
        self.assertIsNone(vehicle_answer('燃油摩托车或电动自行车'))
        self.assertIs(presence_answer('区域内没有背包。','背包'),False)
        self.assertIs(presence_answer('图中有一台笔记本电脑','笔记本电脑'),True)
        self.assertIsNone(presence_answer('区域内没有手机','背包'))
        self.assertIsNone(presence_answer('区域内没有背包，但有一个手机','背包'))

    def test_eight_camera_task_budget_limits_detector_without_counting_skipped_frames(self):
        jpeg=io.BytesIO();Image.new('RGB',(200,200),'white').save(jpeg,format='JPEG')
        yolo=Mock();yolo.detect.return_value=([],200,200)
        shared=SimpleNamespace(yolo=yolo,prober=Mock(),linear_probe=Mock())
        session=LiveRuleSession(compile_rule('有人出现提醒我'),shared,Mock(),Mock(),camera='cam',generation=0,alive=lambda:True)
        for t in range(6):session.observe(jpeg.getvalue(),{'offset':t,'timestamp':100+t,'task_interval_seconds':2})
        self.assertEqual(yolo.detect.call_count,3)
        self.assertEqual(session.evaluated_offset,4)

    def test_normal_gop_bursts_are_not_mistaken_for_model_memory_pressure(self):
        from event_workbench import Workbench
        app=Workbench.__new__(Workbench);app.lock=threading.RLock()
        feed=SimpleNamespace(backlog=3,catching_up=False,recent_drop_at=0,stop=threading.Event());app.feeds={'one':feed}
        self.assertFalse(app._review_pressure())
        feed.backlog=6;self.assertTrue(app._review_pressure())
        feed.backlog=1;feed.recent_drop_at=time.monotonic();self.assertTrue(app._review_pressure())
        with patch('event_workbench.time.monotonic',return_value=feed.recent_drop_at+3):self.assertFalse(app._review_pressure())
        feed.catching_up=True;self.assertTrue(app._review_pressure())
    def test_tracking_is_local_and_reuses_only_plausible_same_class_locations(self):
        tracks=LocalTracks();a=tracks.update([detection()],0)[0]
        b=tracks.update([detection(x=.105)],1)[0]
        self.assertEqual(a['track_id'],b['track_id']);self.assertTrue(b['stationary'])
        c=tracks.update([detection('dog')],2)[0]
        self.assertNotEqual(c['track_id'],b['track_id'])
        self.assertNotEqual(tracks.update([detection()],10)[0]['track_id'],b['track_id'])

    def test_only_explicit_handheld_packaging_is_positive(self):
        for raw in ('A','选择A','纸箱','快递袋。','手里拿着一个纸箱','这个人手里有一个纸箱。','这个人手里拿着一个**纸箱**。','这个人手里拿着一个纸箱和一个快递袋。'):self.assertIs(parcel_answer(raw),True)
        for raw in ('B。','空手','普通包','没有纸箱','不是纸箱'):self.assertIs(parcel_answer(raw),False)
        for raw in ('C','A或B','地上放着纸箱','不清楚','可能拿着纸箱','纸箱或普通包','这个人旁边有一个纸箱','这个人手里拿着一个包裹。'):self.assertIsNone(parcel_answer(raw))

    def test_ambiguous_scores_are_unknown_instead_of_becoming_boolean_attributes(self):
        values=trusted_attributes({'hat_prob':.51,'glasses_prob':.49,'male_prob':.53,'age_probs':{'young':.32}})
        self.assertEqual(values,{})
        self.assertEqual(trusted_attributes({'hat_prob':.95,'glasses_prob':.05})['hat'],True)

    def test_missing_body_and_head_attributes_are_requested_separately(self):
        clip=Mock();clip.image_bytes.return_value=np.eye(1,512,dtype=np.float32)[0]
        shared=SimpleNamespace(yolo=Mock(),prober=Mock(),linear_probe=Mock())
        session=LiveRuleSession(compile_rule('穿红色上衣戴帽子的人出现提醒我'),shared,clip,Mock(),camera='cam',generation=0,alive=lambda:True)
        session._answer=Mock(side_effect=['上衣：红色','帽子：有；眼镜：无'])
        obj={'track_id':1,'pixel_bbox':[20,20,80,180],'attributes':{}}
        with patch('live_rules.fuse_person_attributes',return_value={}):
            session._person(obj,[{'bbox':obj['pixel_bbox']}],{},Image.new('RGB',(200,200),'red'),0)
        self.assertEqual(obj['attributes']['upper'],'red');self.assertIs(obj['attributes']['hat'],True)
        self.assertEqual([c.args[0][1]for c in session._answer.call_args_list],['body_attributes','head_attributes'])

    def test_live_yolo_presence_creates_two_real_independent_evidence_frames_without_vlm(self):
        image=Image.new('RGB',(200,200),'white');ImageDraw.Draw(image).rectangle((40,20,100,180),fill='navy')
        raw=io.BytesIO();image.save(raw,format='JPEG');jpeg=raw.getvalue()
        clip=Mock();clip.image_bytes.return_value=np.eye(1,512,dtype=np.float32)[0]
        yolo=Mock();yolo.detect.return_value=([detection()],200,200)
        shared=SimpleNamespace(yolo=yolo,prober=Mock(),linear_probe=Mock())
        verifier=Mock()
        session=LiveRuleSession(compile_rule('有人出现提醒我'),shared,clip,verifier,camera='cam',generation=3,alive=lambda:True)
        def frame(t):return {'offset':t,'timestamp':100+t,'motion':.01,'image_interval_seconds':2}
        self.assertEqual(session.observe(jpeg,frame(0)),[])
        events=session.observe(jpeg,frame(1));self.assertEqual(len(events),1)
        self.assertEqual(events[0]['event_type'],'semantic')
        self.assertEqual([f['offset']for f in events[0]['evidence']],[0,1])
        self.assertEqual(events[0]['alerts'][0]['generation'],3)
        self.assertEqual(session.observe(jpeg,frame(2)),[])
        self.assertEqual(clip.image_bytes.call_count,2)
        verifier.submit.assert_not_called()

    def test_verification_admission_is_bounded_and_returns_real_model_evidence(self):
        release=threading.Event();entered=threading.Event()
        runner=Mock()
        def ask(*a,**kw):entered.set();release.wait(2);return {'executed':True,'answer':'纸箱','model':'real-fixture'}
        runner.ask.side_effect=ask
        class Runtime:
            @contextmanager
            def foreground_model(self,**kwargs):yield runner
            def foreground_cancelled(self):return False
        verifier=LiveVerifier(Runtime());self.addCleanup(verifier.close)
        jobs=[verifier.submit('cam',b'image','question',lambda:True)for _ in range(4)]
        entered.wait(1)
        self.assertIsNone(verifier.submit('cam',b'image','question',lambda:True))
        release.set()
        self.assertTrue(all(j.result(timeout=3)['executed']for j in jobs))
        self.assertEqual(runner.ask.call_count,4)

    def test_delayed_answers_bind_to_two_original_images_instead_of_later_empty_hands(self):
        jpeg=[]
        for color in ('navy','green','red'):
            im=Image.new('RGB',(200,200),'white');ImageDraw.Draw(im).rectangle((40,20,100,180),fill=color)
            raw=io.BytesIO();im.save(raw,format='JPEG');jpeg.append(raw.getvalue())
        clip=Mock();clip.image_bytes.return_value=np.eye(1,512,dtype=np.float32)[0]
        clip.text.side_effect=[np.eye(1,512,dtype=np.float32)[0]]*3+[np.zeros(512,dtype=np.float32)]*3
        yolo=Mock();yolo.detect.return_value=([detection()],200,200)
        shared=SimpleNamespace(yolo=yolo,prober=Mock(),linear_probe=Mock())
        futures=[Future(),Future()];verifier=Mock();verifier.submit.side_effect=[*futures,None]
        session=LiveRuleSession(compile_rule('有人携带快递包裹出现提醒我'),shared,clip,verifier,camera='cam',generation=3,alive=lambda:True)
        def info(t):return {'offset':t,'timestamp':100+t,'motion':.01}
        self.assertEqual(session.observe(jpeg[0],info(0)),[])
        self.assertEqual(session.observe(jpeg[1],info(1)),[])
        futures[0].set_result({'executed':True,'answer':'这个人手里拿着一个纸箱。'})
        futures[1].set_result({'executed':True,'answer':'纸箱'})
        events=session.observe(jpeg[2],info(2))
        self.assertEqual(len(events),1)
        self.assertEqual([e['jpeg']for e in events[0]['evidence']],jpeg[:2])
        self.assertEqual(events[0]['alerts'][0]['evidence_offsets'],[0,1])
        shared.prober.score_person.assert_not_called()
        self.assertNotEqual(verifier.submit.call_args_list[0].args[1],verifier.submit.call_args_list[1].args[1])


if __name__=='__main__':unittest.main()
