import unittest
from unittest.mock import Mock

from event_workbench import Workbench
from search_ranking import SearchRanking


class SearchPolicyTests(unittest.TestCase):
    def setUp(self):
        self.app = Workbench.__new__(Workbench)
        self.app.log = Mock()
        self.app.store = Mock()
        self.app.store.ranking_hits.side_effect = lambda rows: [dict(r) for r in rows]
        self.runtime = Mock()
        self.app.ranker = SearchRanking(self.app.store, self.runtime)
        self.addCleanup(self.app.ranker.close)
        self.app.structured = Mock()
        self.app.structured.search_structured.return_value = None
        self.app.store.search_candidates.return_value = dict(
            hits=[dict(id=i, score=.5) for i in range(45)], candidates=45,
            query="", ranking={"method": "clip_recall"})

    def test_image_search_keeps_vector_ranking_and_never_sends_reference_to_vlm(self):
        result = self.app.search(image=b"query-image", camera_id="door", start_ts=10, end_ts=20)
        self.assertEqual(result["ranking"]["method"], "clip_similarity")
        self.assertEqual([h["id"] for h in result["hits"]], list(range(20)))
        self.app.structured.search_structured.assert_not_called()
        self.app.store.search_candidates.assert_called_once_with(
            image=b"query-image", camera_id="door", start_ts=10, end_ts=20)
        self.runtime.ranking_model.assert_not_called()

    def test_open_text_search_returns_a_usable_frozen_page_without_model_waiting(self):
        result = self.app.search(text="拿水杯的人")
        self.assertEqual(result["ranking"]["state"], "completed")
        self.assertEqual(result["ranking"]["result_kind"], "similarity")
        self.assertTrue(result["ranking"]["has_more"])
        self.runtime.ranking_model.assert_not_called()

    def test_structured_search_paginates_all_matches_without_a_forty_eight_hit_ceiling(self):
        self.app.structured.search_structured.return_value = dict(
            hits=[], candidate_rows=[dict(id=i) for i in range(90)], candidates=1000,
            query="穿黑衣的人", filters={}, attributes=[], parsed={}, latency_ms=3)
        result = self.app.search(text="穿黑衣的人")
        self.assertEqual(len(result["hits"]), 20)
        self.assertEqual(result["ranking"]["candidate_count"], 90)
        self.assertEqual(result["ranking"]["source_count"], 1000)
        snapshot = result["ranking"]
        while snapshot["has_more"]:
            snapshot = self.app.ranker.more(snapshot["id"], snapshot["batch_end"])
        self.assertEqual(snapshot["order"], list(range(90)))
        self.app.store.search_candidates.assert_not_called()


if __name__ == "__main__":
    unittest.main()
