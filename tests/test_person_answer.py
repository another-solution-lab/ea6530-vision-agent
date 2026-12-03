import unittest
from structured_engine.person_features import parse_vlm_person_answer


class PersonAnswerTests(unittest.TestCase):
    def test_explicit_negative_nouns_are_not_mistaken_for_positive_mentions(self):
        for hat,glasses in [('无帽子','无眼镜'),('没有戴帽子','没有戴眼镜'),('没戴帽子','没戴眼镜'),('未戴头盔','不戴眼镜')]:
            answer=parse_vlm_person_answer(f'黑色；灰色；{hat}；{glasses}；男性；青年；无')
            self.assertIs(answer['hat'],False,(hat,answer))
            self.assertIs(answer['glasses'],False,(glasses,answer))
            self.assertEqual(answer['upper'],'black')

    def test_positive_unknown_and_contradictory_answers_remain_distinct(self):
        positive=parse_vlm_person_answer('上衣颜色：蓝色；帽子：有；眼镜：戴眼镜')
        self.assertIs(positive['hat'],True);self.assertIs(positive['glasses'],True)
        for text in ('帽子：不清楚','帽子：戴帽或无帽','帽子：没有戴帽子，但戴着帽子','帽子：可能戴着帽子'):
            self.assertIsNone(parse_vlm_person_answer(text)['hat'],text)
        self.assertIsNone(parse_vlm_person_answer('眼镜：戴眼镜或无眼镜')['glasses'])
