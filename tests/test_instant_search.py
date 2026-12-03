"""User-requested pages over a frozen ranking must never run generative inference."""
import unittest
from unittest.mock import Mock

from search_ranking import SearchRanking


class InstantSearchTests(unittest.TestCase):
    def setUp(self):
        self.store = Mock()
        self.store.ranking_hits.side_effect = lambda rows: [dict(r, image=f'/image/{r["id"]}') for r in rows]
        self.runtime = Mock()
        self.ranker = SearchRanking(self.store, self.runtime)
        self.addCleanup(self.ranker.close)

    def test_first_twenty_and_ten_more_are_frozen_and_do_not_lease_the_model(self):
        candidates = [dict(id=i, score=1-i/100) for i in range(45)]
        first = self.ranker.register_candidates(candidates, method="clip_similarity", source_count=100)
        candidates.reverse()
        self.assertEqual(first["order"], list(range(20)))
        self.assertEqual(first["source_count"], 100)
        self.assertTrue(first["has_more"])
        self.assertEqual(first["state"], "completed")
        second = self.ranker.more(first["id"], 20)
        self.assertEqual(second["order"], list(range(30)))
        self.assertEqual((second["batch_start"], second["batch_end"]), (21, 30))
        self.assertEqual(self.ranker.more(first["id"], 20), second)
        self.assertEqual(self.store.ranking_hits.call_count, 2)
        self.runtime.ranking_model.assert_not_called()

    def test_only_real_remaining_results_are_returned_and_bad_cursors_are_rejected(self):
        first = self.ranker.register_candidates([dict(id=i) for i in range(23)], method="structured_hybrid")
        with self.assertRaises(ValueError):
            self.ranker.more(first["id"], True)
        with self.assertRaises(RuntimeError):
            self.ranker.more(first["id"], 19)
        last = self.ranker.more(first["id"], 20)
        self.assertEqual(last["order"], list(range(23)))
        self.assertFalse(last["has_more"])
        self.assertEqual(last["batch_added"], 3)
        self.assertEqual(last["result_kind"], "matched")

    def test_cancel_disables_continuation_without_discarding_displayed_results(self):
        first = self.ranker.register_candidates([dict(id=i) for i in range(40)], method="clip_similarity")
        cancelled = self.ranker.cancel(first["id"])
        self.assertEqual(cancelled["order"], first["order"])
        self.assertEqual(cancelled["state"], "cancelled")
        with self.assertRaises(RuntimeError):
            self.ranker.more(first["id"], 20)


if __name__ == "__main__":
    unittest.main()
