import unittest
from detection_rules import compile_rule, validate_rule


class RuleCompilerTests(unittest.TestCase):
    def test_delivery_has_person_bound_parcel_evidence_not_just_two_captions(self):
        p=compile_rule('有人送快递进来了提醒我')
        self.assertEqual(p['kind'],'delivery_arrival')
        self.assertEqual(p['targets'],['person'])
        self.assertEqual(p['carry_items'],[['parcel']])
        self.assertTrue(p['require_transition'])

    def test_dwell_preserves_literal_time_and_attributes(self):
        p=compile_rule('穿黑色上衣的人停留30秒提醒我')
        self.assertEqual(p['kind'],'person_dwell')
        self.assertEqual(p['duration_seconds'],30)
        self.assertEqual(p['attributes']['upper'],'black')
        self.assertEqual(compile_rule('有人停留五分钟提醒我')['duration_seconds'],300)
        self.assertEqual(compile_rule('有人停留两小时提醒我')['duration_seconds'],7200)

    def test_supported_templates_compile_to_different_executors(self):
        for text,kind in [('门口有人出现提醒我','person_presence'),('有人背包出现时提醒我','person_presence'),
                          ('汽车停放超过2分钟提醒我','vehicle_dwell'),('自行车进入时提醒我','vehicle_entry'),
                          ('猫狗进入阳台提醒我','pet_entry'),('包被拿走提醒我','object_removed'),
                          ('有包裹留下提醒我','object_left')]:
            with self.subTest(text=text):self.assertEqual(compile_rule(text)['kind'],kind)

    def test_unknown_actions_and_cancellation_are_not_silently_reduced_to_person_presence(self):
        for text in ['有人跑步提醒我','有人拿水杯出现提醒我','不要创建任务','请查昨天有没有猫',
                     '过10分钟提醒我喝水','有人签收成功提醒我','汽车从左往右跨线提醒我',
                     '每天晚上有人出现提醒我','有人出门提醒我','有人停留XX秒提醒我']:
            with self.subTest(text=text):self.assertIsNone(compile_rule(text))

    def test_invalid_zone_time_and_item_binding_are_rejected(self):
        p=compile_rule('有人送快递进来了提醒我')
        for changes in ({'zone':[[0,0],[2,0],[0,1]]},{'duration_seconds':float('nan')},
                        {'carry_items':[]},{'min_observations':True},{'targets':['dog']},
                        {'attributes':{'upper':{}}},{'targets':[{}]},{'carry_items':[[{}]]}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):validate_rule({**p,**changes})


if __name__=='__main__':unittest.main()
