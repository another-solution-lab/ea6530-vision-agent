import unittest
from tools.evaluate_commercial_holdout import evaluate


class HoldoutMetrics(unittest.TestCase):
    def test_standard_recall_keeps_all_positives_and_unknowns_are_visible(self):
        manifest={'queries':[{'id':'q','text':'case','positive':list('abcdefg'),
                              'negative':['n'],'unknown':['u']}]}
        r=evaluate(manifest,{'q':['a','n','u','b','c','d','e','f','g']})[0]
        self.assertAlmostEqual(r['recall_at_5'],3/7)
        self.assertAlmostEqual(r['precision_at_5_lower'],3/5)
        self.assertEqual(r['unknown_at_5'],1)
        self.assertEqual(r['false_positive_rate'],1)
        self.assertEqual(r['recall'],1)

    def test_empty_predictions_never_earn_precision_and_no_positive_uses_fpr(self):
        base={'id':'q','text':'case','positive':['a'],'negative':['n'],'unknown':[]}
        r=evaluate({'queries':[base]},{'q':[]})[0]
        self.assertEqual((r['precision'],r['recall'],r['f1'],r['precision_at_5_lower']),(0,0,0,0))
        r=evaluate({'queries':[{**base,'positive':[]}]},{'q':['n']})[0]
        self.assertIsNone(r['recall_at_5'])
        self.assertEqual(r['false_positive_rate'],1)
