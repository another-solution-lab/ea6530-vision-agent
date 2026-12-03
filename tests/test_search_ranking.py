import contextlib
import io
import threading
import unittest
from unittest.mock import patch

from search_ranking import SearchRanking


class Store:
    def __init__(self):
        self.pages = []

    def ranking_hits(self, candidates):
        self.pages.append([row["id"] for row in candidates])
        return [dict(row, image="/media/events/" + "a"*32 + f"/frame-{row['id']}.jpg") for row in candidates]

    def open_media_file(self, folder, name):
        return io.BytesIO(name[6:-4].encode())


class Runtime:
    @contextlib.contextmanager
    def ranking_model(self, cancelled):
        yield self

    def ranking_cancelled(self):
        return False


class BatchFiltering(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.service = SearchRanking(self.store, Runtime())
        self.addCleanup(self.service.close)
        self.calls = []
        self.failed = set()
        self.gate = threading.Event()
        self.entered = threading.Event()
        self.addCleanup(self.gate.set)
        self.gate.set()
        def judge(runner, context, raw, cancelled, *, on_evidence):
            n = int(raw)
            self.entered.set()
            self.gate.wait(4)
            if n in self.failed:
                self.failed.remove(n)
                raise RuntimeError('device exception')
            self.calls.append(n)
            if n in (4, 23, 51):
                return 2
            return int(n in (1, 2, 41, 111))
        match = patch('search_ranking.judge_candidate', side_effect=judge)
        match.start()
        self.addCleanup(match.stop)

    def begin(self, n=57):
        return self.service.submit([dict(id=i, clip_rank=i) for i in range(1,n+1)], text='背包的人')

    def finish(self, job):
        future = self.service.jobs[job["id"]].future
        if future:
            future.result(timeout=5)
        return self.service.status(job["id"])

    def test_screen_only_the_requested_slice_and_merge_with_prior_results(self):
        job = self.begin()
        self.assertEqual(job["order"], list(range(1, 21)))
        initial = self.finish(job)
        self.assertEqual(initial["order"], [4,1,2])
        self.assertEqual((initial["batch_added"],initial["percent"]), (3,100))
        self.assertEqual(self.store.pages, [list(range(1,21))])
        for end, gained in [(30,1),(40,0),(50,1),(57,1)]:
            requested = self.service.more(job["id"], initial["batch_end"])
            self.assertEqual(requested["order"], initial["order"])
            repeated = self.service.more(job["id"], initial["batch_end"])
            self.assertEqual(repeated["batch_end"], end)
            initial = self.finish(job)
            self.assertEqual((initial["screened_count"],initial["batch_added"]),(end,gained))
        self.assertEqual(initial["order"], [4,23,51,1,2,41])
        self.assertFalse(initial["has_more"])
        self.assertEqual(self.calls, list(range(1,58)))

    def test_first_twenty_then_each_slice_of_ten_past_one_hundred(self):
        job = self.begin(111)
        for after in range(20,111,10):
            s = self.finish(job)
            self.assertEqual(s["batch_end"],after)
            job = self.service.more(job["id"],after)
            self.assertEqual(job["batch_start"],after+1)
        s = self.finish(job)
        self.assertFalse(s["has_more"])
        self.assertEqual(s["screened_count"],111)
        self.assertIn(111,s["order"])
        self.assertEqual(self.calls,list(range(1,112)))

    def test_failed_inference_is_retried_without_losing_or_rescanning_finished_work(self):
        self.failed.add(5)
        with self.assertLogs('search_ranking',level='WARNING'):
            job = self.begin()
            partial = self.finish(job)
        self.assertEqual((partial["state"],partial["screened_count"],partial["order"]),("unavailable",4,[4,1,2]))
        self.assertTrue(partial["retryable"])
        retry = self.service.more(job["id"],20,retry=True)
        self.assertEqual(self.finish(retry)["screened_count"],20)
        self.assertEqual(self.service.more(job["id"],20,retry=True)["batch_end"],20)
        self.assertEqual(self.calls,list(range(1,21)))

    def test_cancellation_hides_pending_items_and_never_starts_more_work(self):
        self.gate.clear()
        job = self.begin()
        self.assertTrue(self.entered.wait(3))
        self.service.cancel(job["id"])
        self.gate.set()
        final = self.finish(job)
        self.assertEqual(final["state"],"cancelled")
        self.assertEqual(final["order"],[])
        self.assertEqual(final["screened_count"],0)
        with self.assertRaises(RuntimeError):
            self.service.more(job["id"],20)

    def test_second_query_gets_a_turn_before_the_first_page_finishes(self):
        self.gate.clear()
        a = self.begin(20)
        self.assertTrue(self.entered.wait(2))
        b = self.service.submit([dict(id=100, clip_rank=1)], text="拿箱子的人")
        self.gate.set()
        self.finish(a)
        self.finish(b)
        self.assertEqual(self.calls[:3], [1,100,2])

    def test_empty_and_short_last_page(self):
        job = self.begin(0)
        self.assertEqual((job["state"],job["percent"],job["has_more"]),("completed",100,False))
        job = self.begin(1)
        self.assertEqual(self.finish(job)["order"],[1])
