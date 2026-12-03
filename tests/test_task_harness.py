import copy
import unittest
from unittest.mock import Mock
from detection_rules import compile_rule,RULE_SCHEMA
from dialogue_task import interpret_task
from task_harness import plan_request
from task_plan import CREATE_TOOL,NO_ACTION


def advice(tool=NO_ACTION,**kw):
    return dict(executed=True,mode='ea6530_npu',cache_hit=False,model='real-fixture',
                outputs=['聊天'],proposed_tool=tool,model_calls=1,**kw)


class HarnessTests(unittest.TestCase):
    def test_supported_explicit_request_survives_wrong_chat_advice_with_honest_provenance(self):
        text='有人停留30秒提醒我';model=Mock(return_value=advice())
        result=plan_request(text,model)
        model.assert_called_once_with(text)
        self.assertEqual(result['proposed_tool'],CREATE_TOOL)
        self.assertEqual(result['model_proposed_tool'],NO_ACTION)
        self.assertEqual(result['outputs'],['聊天'])
        self.assertEqual(result['routing_source'],'validated_user_request')
        self.assertEqual(result['plan']['duration_seconds'],30)
        self.assertEqual(result['tool_schema'],RULE_SCHEMA)

    def test_model_may_not_drop_a_literal_constraint(self):
        text='有人停留30秒提醒我';wrong=compile_rule(text);wrong['duration_seconds']=0
        result=plan_request(text,Mock(return_value=advice(CREATE_TOOL,plan=wrong)))
        self.assertEqual(result['plan']['duration_seconds'],30)

    def test_failed_mismatched_or_strict_model_is_not_claimed_as_success(self):
        for change in ({'executed':False},{'mode':'model_mismatch'}):
            raw=advice();raw.update(change)
            self.assertEqual(plan_request('有人出现提醒我',lambda _:raw),raw)
        raw=advice();self.assertEqual(plan_request('有人出现提醒我',lambda _:raw,strict_model=True),raw)

    def test_supported_model_choice_is_preserved(self):
        text='有人出现提醒我';raw=advice(CREATE_TOOL,plan=compile_rule(text))
        result=plan_request(text,lambda _:copy.deepcopy(raw))
        self.assertEqual(result['routing_source'],'model_with_rule_validation')
        self.assertEqual(result['plan'],raw['plan'])

    def test_unsupported_and_cancel_requests_do_not_waste_model_calls_or_create_tasks(self):
        for text in ('明天早上八点提醒我开会','有人打架提醒我','有三个人提醒我','不要创建有人出现提醒任务','取消当前任务','不是要创建有人出现提醒任务','不穿黑色上衣的人出现提醒我','帮我搜索穿蓝色上衣的人'):
            model=Mock(side_effect=AssertionError('unnecessary model call'))
            result=plan_request(text,model)
            self.assertFalse(result['executed']);self.assertIsNone(result['plan']);model.assert_not_called()
            decision=interpret_task(text,'cam',[{'id':'cam','name':'门口'}],lambda _:result)
            self.assertFalse(decision['accepted']);self.assertEqual(decision['interpretation']['reason'],'unsupported_capability')

    def test_negative_visual_attribute_is_not_a_cancel_request(self):
        text='不戴帽子的人出现提醒我'
        result=plan_request(text,lambda _:advice())
        self.assertEqual(result['proposed_tool'],CREATE_TOOL)
        self.assertIs(result['plan']['attributes']['hat'],False)
