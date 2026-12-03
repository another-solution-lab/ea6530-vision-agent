import unittest
from detection_rules import compile_rule
from rule_state import RuleState


def frame(t):return {'offset':t,'timestamp':1000+t,'jpeg':b'evidence-'+str(t).encode()}
def person(i=1,**kw):return {'track_id':i,'label':'person','bbox':[.1,.1,.4,.8],**kw}


class TemporalRuleTests(unittest.TestCase):
    def test_removed_item_rearms_when_a_new_verified_baseline_returns(self):
        rule=RuleState(compile_rule('背包被拿走1秒提醒我',cooldown_seconds=0))
        obj={'track_id':2,'label':'backpack','bbox':[.2,.3,.4,.6],'stationary':True}
        rule.observe([obj],frame(0));rule.observe([obj],frame(1))
        rule.observe([],frame(2),absence_verified=True)
        self.assertEqual(len(rule.observe([],frame(3),absence_verified=True)),1)
        rule.observe([obj],frame(4));rule.observe([obj],frame(5))
        rule.observe([],frame(6),absence_verified=True)
        self.assertEqual(len(rule.observe([],frame(7),absence_verified=True)),1)

    def test_restored_arrival_rearms_after_two_new_empty_frames(self):
        plan=compile_rule('有人送快递进来提醒我',cooldown_seconds=0)
        rule=RuleState(plan);rule.restore({'latched':True,'notification_time':1000})
        obj=person(carrying=['parcel'],carry_known=True)
        rule.observe([obj],frame(0));rule.observe([],frame(1));rule.observe([],frame(2))
        self.assertEqual(rule.observe([obj],frame(3)),[])
        self.assertEqual(len(rule.observe([obj],frame(4))),1)

    def test_restart_preserves_latch_and_cooldown_until_verified_clear(self):
        plan=compile_rule('有人出现提醒我',cooldown_seconds=30)
        original=RuleState(plan)
        original.observe([person()],frame(0));original.observe([person()],frame(1))
        saved=original.checkpoint(frame(1))
        restored=RuleState(plan);restored.restore(saved)
        for t in range(2,40):self.assertEqual(restored.observe([person(9)],frame(t)),[])
        restored.observe([],frame(40),quality=False)
        self.assertTrue(restored.restored_latch)
        restored.observe([],frame(41));restored.observe([],frame(42))
        self.assertFalse(restored.restored_latch)
        restored.observe([person(9)],frame(43))
        self.assertEqual(len(restored.observe([person(9)],frame(44))),1)

    def test_notification_cooldown_also_survives_a_tracking_id_change(self):
        rule=RuleState(compile_rule('有人出现提醒我',cooldown_seconds=30))
        rule.observe([person(1)],frame(0));self.assertEqual(len(rule.observe([person(1)],frame(1))),1)
        for t in range(2,31):self.assertEqual(rule.observe([person(2)],frame(t)),[])
        self.assertEqual(len(rule.observe([person(2)],frame(31))),1)

    def test_picking_up_a_box_after_long_dwell_does_not_become_a_new_delivery_arrival(self):
        rule=RuleState(compile_rule('有人送快递进来提醒我',cooldown_seconds=0))
        rule.observe([],frame(0));rule.observe([],frame(1))
        for t in range(2,18):rule.observe([person(carry_known=True)],frame(t))
        for t in range(18,21):self.assertEqual(rule.observe([person(carry_known=True,carrying=['parcel'])],frame(t)),[])

    def test_delivery_needs_bound_parcel_entry_and_two_independent_observations(self):
        rule=RuleState(compile_rule('有人送快递进来了提醒我',cooldown_seconds=0))
        rule.observe([],frame(0));rule.observe([],frame(1))
        self.assertEqual(rule.observe([person(carrying=['backpack'],carry_known=True)],frame(2)),[])
        positive=person(carrying=['parcel'],carry_known=True)
        self.assertEqual(rule.observe([positive],frame(3)),[])
        out=rule.observe([positive],frame(4))
        self.assertEqual(len(out),1);self.assertEqual(out[0]['label'],'疑似快递到访')
        self.assertEqual([f['offset']for f in out[0]['evidence']],[3,4])
        self.assertEqual(rule.observe([positive],frame(5)),[])

    def test_carrying_and_attributes_cannot_be_combined_across_people(self):
        plan=compile_rule('穿黑色上衣背包的人出现提醒我')
        rule=RuleState(plan)
        rows=[person(1,attributes={'upper':'black'},carry_known=True),
              person(2,attributes={'upper':'white'},carrying=['backpack'],carry_known=True)]
        for t in range(5):self.assertEqual(rule.observe(rows,frame(t)),[])

    def test_dwell_time_cannot_advance_from_duplicate_frames_or_a_disconnect(self):
        rule=RuleState(compile_rule('有人停留3秒提醒我'))
        for t in (0,0,0,1,2):self.assertEqual(rule.observe([person()],frame(t)),[])
        self.assertEqual(len(rule.observe([person()],frame(3))),1)
        other=RuleState(compile_rule('有人停留3秒提醒我'))
        other.observe([person()],frame(0));other.observe([person()],frame(1))
        self.assertEqual(other.observe([person()],frame(30)),[])

    def test_existing_delivery_at_creation_is_not_reported_as_new_arrival(self):
        rule=RuleState(compile_rule('有人送快递进来了提醒我'))
        obj=person(carrying=['parcel'],carry_known=True)
        for t in range(6):self.assertEqual(rule.observe([obj],frame(t)),[])
        self.assertEqual(rule.status,'establishing_baseline')

    def test_a_person_remaining_for_minutes_does_not_trigger_again_when_history_is_pruned(self):
        rule=RuleState(compile_rule('有人出现提醒我',cooldown_seconds=0))
        alarms=[]
        for t in range(300):alarms.extend(rule.observe([person()],frame(t)))
        self.assertEqual(len(alarms),1)

    def test_reentry_can_rearm_but_unclear_frames_are_not_empty_evidence(self):
        rule=RuleState(compile_rule('有人出现提醒我',cooldown_seconds=0))
        rule.observe([person()],frame(0));self.assertEqual(len(rule.observe([person()],frame(1))),1)
        rule.observe([],frame(2),quality=False);rule.observe([],frame(3),quality=False)
        self.assertEqual(rule.observe([person()],frame(4)),[])
        rule.observe([],frame(5));rule.observe([],frame(6))
        rule.observe([person()],frame(7));self.assertEqual(len(rule.observe([person()],frame(8))),1)

    def test_left_item_must_be_stationary_and_not_carried(self):
        rule=RuleState(compile_rule('背包留下2秒提醒我',cooldown_seconds=0))
        rule.observe([],frame(0));rule.observe([],frame(1))
        obj={'track_id':2,'label':'backpack','bbox':[.2,.3,.4,.6],'stationary':True,'owner_track_id':1}
        for t in (2,3,4):self.assertEqual(rule.observe([obj],frame(t)),[])
        obj={**obj,'owner_track_id':None}
        for t in (5,6):self.assertEqual(rule.observe([obj],frame(t)),[])
        self.assertEqual(len(rule.observe([obj],frame(7))),1)

    def test_missing_item_needs_an_established_baseline_and_verified_absence(self):
        rule=RuleState(compile_rule('背包被拿走3秒提醒我',cooldown_seconds=0))
        obj={'track_id':2,'label':'backpack','bbox':[.2,.3,.4,.6],'stationary':True}
        rule.observe([obj],frame(0));rule.observe([obj],frame(1))
        for t in (2,3,4,5):self.assertEqual(rule.observe([],frame(t)),[])
        for t in (6,7,8):self.assertEqual(rule.observe([],frame(t),absence_verified=True),[])
        out=rule.observe([],frame(9),absence_verified=True)
        self.assertEqual(len(out),1);self.assertEqual(out[0]['evidence'][0]['offset'],1)


if __name__=='__main__':unittest.main()
