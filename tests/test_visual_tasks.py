import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
from camera_registry import Registry
from dialogue_task import interpret_task
from event_store import EventStore
from task_plan import SCHEMA, CREATE_TOOL

PLAN = {'version':1,'condition':'一个穿红色上衣的人','negative_condition':'一个穿蓝色上衣的人'}


class VisualTaskTests(unittest.TestCase):
    def result(self, **changes):
        return dict(dict(executed=True,mode='ea6530_npu',cache_hit=False,
                         model='InternVL3.5-1B/flash64-a16w8',tool_schema=SCHEMA,
                         proposed_tool=CREATE_TOOL,plan=PLAN),**changes)

    def test_nonparcel_instruction_is_selected_by_the_live_model(self):
        infer=Mock(return_value=self.result())
        out=interpret_task('穿红色上衣的人出现时提醒我','door',[{'id':'door','name':'家门口'}],infer)
        self.assertTrue(out['accepted'])
        self.assertEqual(out['plan'],PLAN)
        self.assertEqual(out['interpretation']['tool_arguments'],{'camera_id':'door','plan':PLAN})
        infer.assert_called_once_with('穿红色上衣的人出现时提醒我')

    def test_cached_or_invalid_model_decisions_never_create(self):
        for extra in ({'executed':False,'cache_hit':True,'origin_mode':'ea6530_npu'},
                      {'mode':'model_mismatch'}, {'proposed_tool':'no_action'},
                      {'plan':dict(PLAN,condition=PLAN['negative_condition'])}):
            out=interpret_task('有猫出现时提醒我','door',[{'id':'door','name':'家门口'}],
                               Mock(return_value=self.result(**extra)))
            self.assertFalse(out['accepted'])

    def test_generic_plan_survives_restart_pause_resume_and_delete(self):
        with TemporaryDirectory() as folder:
            reg=Registry(Path(folder));cid=reg.add('家门口','rtsp://127.0.0.1/test','tcp',{'codec':'h264'})
            reg.set_task(cid,True,'红色上衣出现提醒',plan=PLAN,limit=4)
            reg=Registry(Path(folder))
            reg.set_task(cid,False,limit=4);reg.set_task(cid,True,limit=4)
            self.assertEqual(json.loads(reg.get(cid)['task_plan']),PLAN)
            reg.delete_task(cid)
            self.assertIsNone(reg.get(cid)['task_plan'])

    def test_semantic_alert_uses_the_condition_in_storage_and_event_tags(self):
        with TemporaryDirectory() as folder:
            store=EventStore(Path(folder),Mock())
            event=dict(camera_name='家门口',event_type='semantic',source_kind='rtsp',start=10,end=11,
                       peak=11,start_offset=1,end_offset=2,peak_offset=2,state='recorded',reason='motion',
                       scores={},thresholds={},evidence=[dict(offset=off,timestamp=9+off,jpeg=b'frame',
                       vector=np.ones(512,dtype='<f4'),scores={})for off in (1,2)],alerts=[dict(type='semantic',time=11,
                       label=PLAN['condition'],condition=PLAN['condition'],generation=1)])
            eid=store.save_event('door',event,b'\x00\x00\x00\x14ftypisom\x00\x00\x00\x00isom')
            alert=store.list_alerts()[0]
            self.assertEqual(alert['type'],'semantic')
            self.assertEqual(alert['title'],'疑似'+PLAN['condition'])
            self.assertEqual(store.detail(eid)['alerts'][0]['label'],PLAN['condition'])


if __name__=='__main__':unittest.main()
