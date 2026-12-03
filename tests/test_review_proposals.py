import sqlite3
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from review_proposals import _feedback_order, proposal_order


class ProposalsTest(unittest.TestCase):
    def setUp(self):
        self.conn=sqlite3.connect(":memory:")
        self.addCleanup(self.conn.close)
        self.conn.executescript("""CREATE TABLE events(id,folder,source_kind);
            CREATE TABLE evidence(event,file,model_crop_file,vec);""")
        self.clip=SimpleNamespace()
        self.hits=[]
        self.bank=np.eye(4,512,dtype="<f4")
        for i,feature in enumerate([3,2,1,0],1):
            folder=f"{i:032x}"
            self.conn.execute("INSERT INTO events VALUES(?,?,?)",(i,folder,"rtsp"))
            crop="crop-1.jpg" if i==3 else None
            self.conn.execute("INSERT INTO evidence VALUES(?,?,?,?)",(i,"frame-1.jpg",crop,self.bank[feature].tobytes()))
            self.hits.append(dict(id=i,matched_image=f"/media/events/{folder}/{crop or 'frame-1.jpg'}"))
    @contextmanager
    def db(self):
        yield self.conn

    def test_explicit_bag_types_still_use_their_visual_anchors(self):
        with patch("review_proposals._model_bank",return_value=True),patch("review_proposals._bag_bank",return_value=self.bank):
            self.assertEqual(proposal_order(self,self.hits,text="背双肩包的人",interleave=False)[0],4)
            self.assertEqual(proposal_order(self,self.hits,text="背斜挎包的人",interleave=False)[0],3)
            self.assertEqual(proposal_order(self,self.hits,text="背着书包的人",interleave=False),[3,4,1,2])
            self.hits[2]["matched_image"]=self.hits[2]["matched_image"].replace("crop","frame")
            self.assertEqual(proposal_order(self,self.hits,text="背着书包的人",interleave=False),[4,1,2,3])

    def test_rank_sum_uses_original_five_images_and_excludes_each_seeds_own_vote(self):
        ranks = list(range(1, 8))
        vectors = {r: self.bank[i] for r, i in zip(ranks, (0, 1, 1, 1, 2, 1, 0))}
        self.assertEqual(_feedback_order(vectors, ranks), [2, 3, 1, 6, 4, 5, 7])
        # Images outside the first five cannot replace missing seed images.
        self.assertEqual(_feedback_order({r: vectors[r] for r in (4, 6, 7)}, ranks), ranks)

    def test_only_plain_worn_bag_text_uses_visual_feedback(self):
        plain = ["背包的人", "背着包的人", "请帮我搜索视频里身上背着一个包的人", "身背背包的行人"]
        other = ["背包", "手提包的人", "没有背包的人", "背包的人在跑", "背红色包的人",
                 "穿蓝色上衣背着包的人", "办公室里放着一个背包", "背着双肩包的人",
                 "背斜挎包的人", "背书包的人", "拿箱子的人"]
        with patch("review_proposals._feedback_order", wraps=_feedback_order) as feedback, \
                patch("review_proposals._model_bank", return_value=None):
            for query in plain:
                feedback.reset_mock()
                self.assertEqual(proposal_order(self, self.hits, text=query, interleave=False), [1, 2, 3, 4])
                feedback.assert_called_once()
            for query in other:
                feedback.reset_mock()
                proposal_order(self, self.hits, text=query, interleave=False)
                feedback.assert_not_called()
            proposal_order(self, self.hits, text="背包的人", reference=b"reference")
            feedback.assert_not_called()
    def test_reference_generic_and_cancellation(self):
        def check():
            return True
        with patch("review_proposals._model_bank",side_effect=AssertionError):
            self.assertEqual(sorted(proposal_order(self,self.hits,text="背包的人",reference=b"file")),list(range(1,5)))
            self.assertEqual(sorted(proposal_order(self,self.hits,text="背包")),list(range(1,5)))
            self.assertEqual(sorted(proposal_order(self,self.hits,text="手提袋不算背包")),list(range(1,5)))
            with self.assertRaises(InterruptedError):
                proposal_order(self,self.hits,text="背包的人",cancelled=check)
    def test_missing_bank_no_write_no_rank_loss(self):
        with patch("review_proposals._model_bank",return_value=None):
            self.assertEqual(proposal_order(self,self.hits,text="拿箱子的人"),[1,2,3,4])
        self.assertEqual(self.conn.execute("SELECT count(*) FROM evidence").fetchone()[0],4)
