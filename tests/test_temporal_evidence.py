"""Replay evidence scores without any images, device or model runtime."""
import unittest
from clip_runtime.temporal_evidence import classify


def frames(points, times=None):
    return [{'frame_id': i, 'offset': t, 'cosine': pos, 'counter_cosine': neg}
            for i, ((pos, neg), t) in enumerate(zip(points, times or range(len(points))))]


def decide(points, crop=None, *, times=None, seconds=2, prompt='画面中有纸箱'):
    observations = frames(points, times)
    anchors = [observations[i] for i in sorted({0, len(points)//2, len(points)-1})]
    roi = dict(frame_id=crop[0], cosine=crop[1], counter_cosine=crop[2]) if crop else None
    return classify(observations, anchors, roi, threshold=.20, hold=.15, seconds=seconds, prompt=prompt)


class TemporalEvidenceTests(unittest.TestCase):
    def test_positive_roi_corroborates_a_borderline_full_frame(self):
        points = [(.26, .11), (.24, .11), (.18, .12)]
        self.assertEqual(decide(points)['state'], 'pending')
        actual = decide(points, (1, .27, .10))
        self.assertEqual((actual['decision_rule'], actual['state']), ('roi_corrob_positive','confirmed'))
        self.assertEqual(actual['strong_hits'], 2)

    def test_local_positive_cannot_confirm_on_its_own(self):
        points = [(.18, .12), (.18, .12), (.18, .12)]
        result = decide(points, (1, .30, .08))
        self.assertEqual((result['roi_vote'],result['state']), ('unpaired_or_weak','pending'))

    def test_local_negative_cannot_reverse_unambiguously_positive_scene(self):
        points = [(.25, .10), (.22, .12), (.24, .11)]
        self.assertEqual(decide(points, (1, .09, .30))['decision_rule'], 'full_positive')

    def test_negative_roi_needs_independent_parent_and_temporal_counterevidence(self):
        points = [(.11,.24), (.17,.20), (.12,.24)]
        self.assertEqual(decide(points)['state'], 'pending')
        self.assertEqual(decide(points, (0, .08, .25))['decision_rule'], 'roi_corrob_counter')
        self.assertEqual(decide(points, (1, .08, .25))['state'], 'pending')
        self.assertEqual(decide([(.11,.24),(.18,.21),(.18,.21)], (0,.08,.25))['state'], 'pending')

    def test_even_unsampled_strong_opposition_blocks_confirmation_and_filtering(self):
        points = [(.26,.10),(.10,.25),(.26,.10),(.26,.10),(.26,.10)]
        self.assertEqual(decide(points, (2,.27,.10))['decision_rule'], 'conflicting_full_frames')
        inverse = [(b,a) for a,b in points]
        self.assertEqual(decide(inverse,(2,.10,.27))['decision_rule'], 'conflicting_full_frames')

    def test_short_or_discontinuous_intervals_and_relations_remain_pending(self):
        points = [(.25,None),(.26,None),(.23,None)]
        for kwargs in [dict(times=[0,.3,.5]),dict(times=[0,.5,3]),
                       dict(times=[0,0,0],seconds=0),dict(prompt='有人手里拿着纸箱')]:
            self.assertEqual(decide(points,(1,.32,None),**kwargs)['state'], 'pending')

    def test_no_counter_or_useful_crop_allows_independent_positive_evidence(self):
        self.assertEqual(decide([(.25,None),(.26,None),(.23,None)])['state'],'confirmed')


if __name__ == '__main__':
    unittest.main()
