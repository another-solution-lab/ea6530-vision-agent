import io,unittest
from PIL import Image
from deep_query import compile_intent,observation,fact_matches,recall_queries
from deep_evidence import verify_view,subject_views
from search_match import prepare_deep_query

class VisualIntentTests(unittest.TestCase):
 def test_natural_intent_is_removed_without_losing_same_person_requirements(self):
  s=compile_intent('麻烦帮我找一下穿黑色上衣且戴帽子的人')
  self.assertEqual(s.visual,'穿黑色上衣且戴帽子的人');self.assertEqual(s.checks,(('upper','black'),('hat',True)));self.assertFalse(s.final_check)
 def test_unrecognised_attributes_and_bag_color_are_not_dropped(self):
  self.assertIn(('bag_color','white'),compile_intent('穿红色上衣背着白色背包的人').checks)
  self.assertTrue(compile_intent('穿红色条纹衣服且背包的人').final_check)
  self.assertTrue(compile_intent('拿蓝色手机的人').final_check)
  self.assertTrue(compile_intent('穿红色上衣且站在门口的人').final_check)
 def test_negation_disjunction_multi_person_and_temporal_are_not_silently_rewritten(self):
  for text in ('不穿黑色衣服的人','穿红色或蓝色衣服的人'):
   i=compile_intent(text);self.assertEqual(i.checks,());self.assertTrue(i.final_check)
  i=compile_intent('两个穿不同颜色衣服的人');self.assertFalse(i.person);self.assertTrue(i.final_check)
  self.assertTrue(compile_intent('有人放下纸箱').temporal)
 def test_recall_expands_literal_conditions_without_inventing_or_hard_filtering(self):
  intent=compile_intent('穿蓝色上衣且背着斜挎包的人')
  self.assertEqual(recall_queries(intent),[intent.visual,'穿蓝色上衣的人','背着斜挎包的人'])
  disjunction=compile_intent('穿红色或蓝色衣服的人')
  self.assertEqual(recall_queries(disjunction),[disjunction.visual])
 def test_hand_items_can_require_multiple_visible_objects(self):
  i=compile_intent('拿箱子和手机的人');self.assertIn(('hands','parcel'),i.checks);self.assertIn(('hands','phone'),i.checks)
  v=observation('hands','手机、纸箱');self.assertTrue(fact_matches('hands',v,'phone'));self.assertTrue(fact_matches('hands',v,'parcel'))
 def test_speculative_negative_and_scale_echo_are_not_positive_observations(self):
  for s in ('可能是红色','不是红色','无红色衣服','红色或者蓝色','红色，上衣颜色是蓝色'):
   self.assertIsNone(observation('upper',s))
  self.assertEqual(observation('upper','浅蓝色'),{'blue'});self.assertEqual(observation('upper','此人的上衣是红色'),{'red'});self.assertTrue(observation('glasses','此人戴着眼镜'));self.assertFalse(observation('glasses','此人没有戴眼镜'));self.assertEqual(observation('bag','此人背着一个黑色双肩包'),'backpack');self.assertFalse(observation('hat','衣服兜帽'))
  self.assertTrue(fact_matches('upper',{'orange'},'yellow'))
 def test_clear_consistent_facts_survive_extra_prose_but_type_conflicts_do_not(self):
  self.assertEqual(observation('bag','这个人携带的是一个双肩包'),'backpack')
  self.assertEqual(observation('bag','这人的包是一个双肩包。'),'backpack')
  self.assertEqual(observation('bag','此人所携带的包是一个双肩包。'),'backpack')
  self.assertEqual(observation('bag','该包是一个手提包。'),'handbag')
  self.assertIsNone(observation('bag','此人所携带的包可能是双肩包。'))
  self.assertTrue(observation('glasses','从图片中可以看出，这个人确实戴着一副眼镜。因此答案是：\n\n**戴眼镜**'))
  self.assertIsNone(observation('glasses','图中这个人戴眼镜。结论这个人未戴眼镜。'))
  self.assertEqual(observation('bag','这个人携带的包是一个双肩包。背景里也有植物和门。'),'backpack')
  self.assertIsNone(observation('bag','这个人背的是双肩包。也可能是一个斜挎包。'))
  self.assertIsNone(observation('bag','这个人背的是双肩包。不是双肩包，而是斜挎包。'))
  self.assertEqual(observation('hands','在图片中，中央人物手里拿着一个手机。答案是手机。'),{'phone'})
  self.assertIsNone(observation('hands','旁边桌上有手机，人站在它旁边。'))
 def test_object_name_is_not_removed_as_a_field_prefix(self):
  self.assertEqual(observation('hands','包'),{'bag'})
  self.assertFalse(fact_matches('hands',observation('hands','包'),'phone'))
 def test_bag_option_glossary_does_not_override_subject_bound_conclusion(self):
  answer='图中这个人携带的是手提包。\n- 双肩包：通常是背着携带。\n- 斜挎包：一般是斜背。\n因此答案是：\n手提包'
  self.assertEqual(observation('bag',answer),'handbag')
  self.assertIsNone(observation('bag','图中这个人背的是双肩包。这个人携带的是斜挎包。'))
  self.assertEqual(observation('bag','此人的包是双肩包。更可能是一个双肩包。其他选项：如果选择手提包，需要有把手。综上可以确定此人携带的是双肩包。'),'backpack')
 def test_every_condition_is_checked_on_one_subject_with_no_partial_positive(self):
  intent=compile_intent('穿红色上衣且背着双肩包的人')
  for answers in ({'upper':'红色','bag':'无包'},{'upper':'蓝色','bag':'双肩包'}):
   def ask(raw,question,kind,box):return dict(answer=answers[kind],executed=True)
   grade,proof=verify_view(intent,{'raw':b'person','verified_person':True},ask,prepare_deep_query(intent.original));self.assertEqual(grade,0)
 def test_spatial_residual_uses_scene_and_explicit_subject_without_merging_people(self):
  intent=compile_intent('穿红色上衣且牵着狗的人');calls=[]
  def ask(raw,question,kind,box):
   calls.append((raw,question));return dict(answer='红色'if kind=='upper'else'A',executed=True)
  grade,_=verify_view(intent,{'raw':b'person','scene':b'full-scene','verified_person':True},ask,prepare_deep_query(intent.visual))
  self.assertEqual(grade,2);self.assertEqual(calls[-1][0],b'full-scene');self.assertIn('框内此人',calls[-1][1])
 def test_occluding_backpack_pixels_do_not_veto_visible_garment(self):
  intent=compile_intent('穿红色上衣的人')
  grade,_=verify_view(intent,{'raw':b'person','verified_person':True,'colors':{'upper':{'black':.94}}},lambda *a:dict(answer='红色'),prepare_deep_query(intent.visual))
  self.assertEqual(grade,2)
 def test_unknown_or_tiny_facial_detail_stays_uncertain(self):
  intent=compile_intent('戴眼镜的人');calls=[]
  grade,proof=verify_view(intent,{'raw':b'person','verified_person':True,'head_pixels':12},lambda *a:calls.append(a),prepare_deep_query(intent.original))
  self.assertEqual(grade,1);self.assertEqual(calls,[]);self.assertTrue(proof['unclear'])
 def test_real_subject_crop_and_head_crop_preserve_original_boxes(self):
  b=io.BytesIO();Image.new('RGB',(1920,1080),'red').save(b,'JPEG')
  view=subject_views(b.getvalue(),[{'bbox':[300,100,600,1000]}])[0]
  self.assertEqual(view['bbox'],[300.,100.,600.,1000.]);self.assertEqual(view['width'],1920)
  with Image.open(io.BytesIO(view['raw']))as im:self.assertGreater(im.height,800);self.assertLess(im.width,1920)
  self.assertGreater(view['head_pixels'],32);self.assertTrue(view['verified_person'])
 def test_deep_views_do_not_silently_discard_people_after_the_eighth(self):
  b=io.BytesIO();Image.new('RGB',(1920,600),'gray').save(b,'JPEG')
  boxes=[{'bbox':[x*200+10,20,x*200+150,550]}for x in range(9)]
  views=subject_views(b.getvalue(),boxes)
  self.assertEqual(len(views),9);self.assertEqual(views[-1]['bbox'],boxes[-1]['bbox'])
