import unittest
from structured_engine.hybrid_search import HybridSearchEngine


class HybridEvidenceTests(unittest.TestCase):
    def test_missing_or_neutral_hat_cannot_match_both_opposite_conditions(self):
        records={i:{'width':100,'height':200,'persons':[{'person_id':1,'bbox':[0,0,100,200],
                 'fused':fused}]} for i,fused in enumerate(({}, {'hat_prob':.5}, {'hat_prob':.8}, {'hat_prob':.2}))}
        engine=HybridSearchEngine(records,{})
        self.assertEqual(engine.search('戴帽子的人',accepted_only=True)['accepted'],[2])
        self.assertEqual(engine.search('没戴帽子的人',accepted_only=True)['accepted'],[3])

    def test_later_pages_keep_scores_and_the_person_who_satisfied_all_conditions(self):
        records={}
        for i in range(45):
            records[i]={'width':960,'height':540,'persons':[
                {'person_id':1,'bbox':[0,0,100,300],'fused':{'upper_probs':{'black':.9},'hat_prob':.1}},
                {'person_id':2,'bbox':[150,0,300,300],'fused':{'upper_probs':{'black':.95},'hat_prob':.95}}]}
        result=HybridSearchEngine(records,{}).search('穿黑色衣服且戴帽子的人',accepted_only=True)
        self.assertEqual(len(result['accepted']),45)
        self.assertEqual(len(result['ranked']),45)
        self.assertTrue(all(score>1 for _,score in result['ranked']))
        self.assertTrue(all(m['person_id']==2 for m in result['person_matches'].values()))


if __name__=='__main__':unittest.main()
