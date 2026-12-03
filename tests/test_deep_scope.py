import unittest
from datetime import datetime
from zoneinfo import ZoneInfo
from deep_scope import resolve_scope
from deep_query import compile_intent

class NaturalScopeTests(unittest.TestCase):
 def setUp(self):self.now=datetime(2026,12,3,15,0,tzinfo=ZoneInfo('Asia/Shanghai'))
 def test_relative_date_is_resolved_and_intersected_without_expanding_chosen_bounds(self):
  start=datetime(2026,12,2,10,0,tzinfo=self.now.tzinfo).timestamp()
  visual,scope=resolve_scope('帮我找昨天穿红色上衣的人',{'start_ts':start,'end_ts':self.now.timestamp()},now=self.now)
  self.assertNotIn('昨天',visual);self.assertEqual(scope['start_ts'],start)
  self.assertEqual(scope['end_ts'],datetime(2026,12,3,tzinfo=self.now.tzinfo).timestamp())
  self.assertEqual(compile_intent('我想找昨天穿红色上衣的人',visual=visual).checks,(('upper','red'),))
  visual,scope=resolve_scope('帮我找我昨天看到的穿红色上衣的人',{},now=self.now)
  self.assertEqual(visual,'穿红色上衣的人')
 def test_conflicting_and_ambiguous_dates_are_not_guessed(self):
  with self.assertRaises(ValueError):resolve_scope('昨天红衣服',{'start_ts':self.now.timestamp()},now=self.now)
  with self.assertRaises(ValueError):resolve_scope('昨天或前天的人',{},now=self.now)
  with self.assertRaises(ValueError):resolve_scope('2026年2月30日的人',{},now=self.now)
 def test_exact_unique_camera_name_is_resolved_and_cannot_override_original_camera(self):
  cameras=[{'id':'front','name':'家门口'},{'id':'hall','name':'客厅'}]
  visual,scope=resolve_scope('找家门口戴帽子的人',{},cameras,now=self.now)
  self.assertEqual(scope['camera_id'],'front');self.assertNotIn('家门口',visual)
  with self.assertRaises(ValueError):resolve_scope('家门口有人',{'camera_id':'hall'},cameras,now=self.now)
 def test_unrecognised_qualifiers_and_multi_camera_phrases_remain_in_visual_condition(self):
  visual,scope=resolve_scope('家门口或客厅的人',{},[{'id':'f','name':'家门口'},{'id':'h','name':'客厅'}],now=self.now)
  self.assertEqual(visual,'家门口或客厅的人');self.assertFalse(scope)
