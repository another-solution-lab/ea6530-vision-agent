from contextlib import contextmanager
import io
import json
from pathlib import Path
import unittest

from PIL import Image
from search_match import SearchMatchError, judge_candidate, prepare_query


def image(color):
    f=io.BytesIO()
    Image.new("RGB",(64,32),color).save(f,format="PNG")
    return f.getvalue()


class Runner:
    def __init__(self, answer, *, ready=True):
        self.answer=answer
        self.ready=ready
        self.calls=[]
    @contextmanager
    def resident_image(self):
        yield self.ready
    def ask(self, source, prompt, cancelled):
        self.calls.append((source,prompt))
        if isinstance(self.answer,Exception):
            raise self.answer
        return {"answer":self.answer}


class CandidateMatchTests(unittest.TestCase):
    def evaluate(self,text,answer):
        runner=Runner(answer)
        result=judge_candidate(runner,prepare_query(text),image("blue"),lambda:False)
        self.assertEqual(len(runner.calls),1)
        return result
    def test_open_bag_evidence_and_hand_carried_exclusion(self):
        q="请帮我查找背着包的人"
        self.assertEqual(self.evaluate(q,"包体=背部有黑色背包；包带=从右肩通向左髋；手中=手机"),2)
        self.assertEqual(self.evaluate(q,"包体=黑色背包；包带=肩带从右肩垂下；手中=无"),1)
        for answer in ("包体=黑色；包带=单手提；手中=包", "包体=背包；包带=背在肩上；手中=无",
                       "包体=背部黑色包；包带=不清；手中=黑色背包", "无人"):
            self.assertEqual(self.evaluate(q,answer),0)
    def test_compound_requires_the_same_person(self):
        q="穿蓝色上衣背着斜挎包的人"
        self.assertEqual(self.evaluate(q,"人物1：上衣=蓝色；背包=黄色斜挎包；手中=空"),2)
        self.assertEqual(self.evaluate(q,"人物1：上衣=蓝色；背包=没有包；手中=手机；人物2：上衣=黑色；背包=黄色斜挎包；手中=无"),0)
        self.assertEqual(self.evaluate(q,"人物1：上衣=蓝色；人物2：背包=斜挎包；手中=无"),0)
        self.assertEqual(self.evaluate(q,"上衣=蓝色；背包=单肩，手提；手中=背包"),0)
        self.assertEqual(self.evaluate(q,"上衣=不是蓝色；背包=斜挎；手中=无"),0)
        self.assertEqual(self.evaluate("蓝衣斜挎","上衣=深蓝色；背包=黄色斜挎包；手中=手机"),2)
        self.assertEqual(self.evaluate("穿蓝色上衣并背着包的人","上衣=蓝色；包体=黑色背包在后背；包带=右肩通向包体；手中=无"),2)
        self.assertEqual(self.evaluate("穿蓝色上衣并背着包的人","上衣=黑色；包体=黑色背包在后背；包带=右肩通向包体；手中=无"),0)
        self.assertEqual(self.evaluate("穿橙色衣服的人","上衣=黄色；背包=无；手中=手机"),1)

    def test_worn_bag_field_can_omit_the_noun_only_with_location_and_a_strap_route(self):
        query = "背包的人"
        for body,strap,expected in [
            ("米色，位于人物的右肩上","从人物的右肩延伸到右腰",2),
            ("黑色，位于人物背部，靠近腰部","包带从人物的背部延伸到腰部",1),
            ("灰色，位于人物肩上","从人物肩部延伸到包的顶部",2),
            ("灰色外套，位于人物的上半身","未见明显的包带",0),
            ("黑色，位于人物肩上","未见包带",0),
            ("黑色，位于人物的右肩上","从门口延伸到墙面",0),
            ("背包，颜色黑色，位于人物背部","从人物的背部延伸到门口",0),
        ]:
            with self.subTest(body=body,strap=strap):
                self.assertEqual(self.evaluate(query,f"**包体**：{body}；**包带**：{strap}；**手中**：手机"),expected)
    def test_held_carton_matches_only_confirmed_packaging_in_a_persons_hands(self):
        q="有人手里抱着纸箱"
        for hands,grade in [("橙色和绿色的水果盒",2),("黑色手提袋",0),("脚边有一个纸箱",0),("看起来像纸盒",0),("机顶盒",0),("没有拿纸箱",0)]:
            self.assertEqual(self.evaluate(q,"上衣=黑色；背包=无；手中="+hands),grade)
        root=Path(__file__).resolve().parents[1]
        rows=json.loads((root/"tests/fixtures/held-carton.json").read_text())["rows"]
        self.assertEqual([r["event_id"] for r in rows if self.evaluate("拿箱子的人",r["answer"])],[13])
    def test_direct_image_pair_and_graded_visual_evidence(self):
        ctx=prepare_query("",image("red"));runner=Runner("参考图=红色汽车；候选图=红色小轿车；等级=2")
        self.assertEqual(judge_candidate(runner,ctx,image("blue"),lambda:False),2)
        self.assertEqual(len(runner.calls),1)
        with Image.open(io.BytesIO(runner.calls[0][0])) as panel:
            self.assertEqual(panel.size,(448,448));self.assertEqual(panel.getpixel((224,112)),(255,0,0));self.assertEqual(panel.getpixel((224,335)),(0,0,255))
        for answer,want in [("上图=红色夹克；下图=橙色夹克；等级=1",1),
                            ("上图=蓝色外套背着挎包；下图=蓝色外套但没有包；等级=2",0),
                            ("上图=一个人；下图=一个人；等级=2",0),("2",0),("上图=红色夹克；下图=蓝色夹克；等级=10",0)]:
            self.assertEqual(judge_candidate(Runner(answer),ctx,image("green"),lambda:False),want)
    def test_exact_uploaded_bytes_match_without_runner_but_reencoded_pixels_use_model(self):
        reference = image("red")
        ctx = prepare_query("", reference)
        evidence = []
        self.assertEqual(judge_candidate(None, ctx, reference, lambda: False,
                                         on_evidence=evidence.append), 2)
        self.assertTrue(evidence[0]["same_image"])
        self.assertTrue(evidence[0]["parsed"])
        self.assertIn("SHA-256", evidence[0]["answer"])
        with self.assertRaises(InterruptedError):
            judge_candidate(None, ctx, reference, lambda: True)

        different = io.BytesIO()
        with Image.open(io.BytesIO(reference)) as pixels:
            pixels.save(different, format="PNG", compress_level=0)
        self.assertNotEqual(different.getvalue(), reference)
        runner = Runner("上图：红色汽车；下图：蓝色汽车；等级：0")
        self.assertEqual(judge_candidate(runner, ctx, different.getvalue(), lambda: False,
                                         on_evidence=evidence.append), 0)
        self.assertEqual(len(runner.calls), 1)
        self.assertEqual(evidence[1]["method"], "image")

    def test_image_rejects_echoes_and_requires_subject_evidence(self):
        ctx = prepare_query("", image("gray"))
        template = "上图=可见特征；下图=可见特征；等级=2均相似"
        same_bag = "穿浅色外套，背着黑色双肩包，背景是书架"
        def grade(upper, lower, declaration):
            answer = f"上图：{upper}；下图：{lower}；等级：{declaration}"
            return judge_candidate(Runner(answer), ctx, image("blue"), lambda: False)
        proof = []
        self.assertEqual(judge_candidate(Runner(template), ctx, image("blue"), lambda: False,
                                         on_evidence=proof.append), 0)
        self.assertFalse(proof[0]["parsed"])
        for upper, lower, declaration, expected in [
                ("有人，背景有黑色轿车", "有人，背景有黑色轿车", "2", 0),
                (same_bag, same_bag, "2均相似，1部分相似", 1),
                (same_bag, same_bag, "2均相似，0不同", 0),
                (same_bag, same_bag, "2均相似，1部分相似，0不同", 0),
                (same_bag, same_bag, "2不同", 0),
                (same_bag, same_bag, "0不同。"+template, 0),
                (same_bag, "穿浅色外套，手提黑色双肩包", "2", 0),
                (same_bag, "穿浅色外套，背着黑色斜挎包", "2", 1),
                ("穿蓝色上衣，手里抱着纸箱", "穿蓝色上衣，手里拿着杯子", "2", 0),
                ("穿浅色外套，背着黑色双肩包，手里拿着杯子", same_bag, "2", 2),
                ("红色汽车", "一只红色小狗", "2", 0),
                ("一只棕色金毛犬", "一只棕色金毛犬", "1", 1)]:
            with self.subTest(upper=upper, lower=lower, declaration=declaration):
                self.assertEqual(grade(upper,lower,declaration), expected)

    def test_labelled_image_person_color_and_carrying_evidence(self):
        ctx = prepare_query("", image("gray"))
        def side(who, garment, item):
            return f"- 主体：{who}  \n- 显眼的衣色：{garment}  \n- 携带物：{item}"
        ref = side("背着黑色背包的男子", "灰色", "黑色背包")
        for candidate, native, expected in [
                (ref, 2, 2),
                (side("背着背包的人", "灰色", "背包"), 2, 1),
                (side("一个人", "灰色", "黑色背包"), 2, 0),
                (side("手提着黑色背包的女子", "灰色", "黑色背包"), 2, 0),
                (side("背着黑色背包的男子", "灰色", "没有明显携带物"), 2, 0),
                (side("背着黑色背包的男子", "灰色", "红色背包"), 2, 0),
                (side("穿黑色夹克背着黑色背包的人", "白色", "黑色背包"), 2, 0),
                (side("背着黑色背包的人", "蓝色", "黑色背包"), 2, 0),
                (ref, 0, 0)]:
            answer = f"上图：\n{ref}\n\n下图：\n{candidate}\n\n等级：{native}"
            with self.subTest(candidate=candidate, native=native):
                self.assertEqual(judge_candidate(Runner(answer),ctx,image("blue"),lambda:False),expected)

    def test_nonempty_malformed_is_zero_failures_and_cancellation_are_separate(self):
        ctx=prepare_query("窗边的一只狗");proof=[]
        self.assertEqual(judge_candidate(Runner("看着像是的"),ctx,image("red"),lambda:False,on_evidence=proof.append),0)
        self.assertFalse(proof[0]["parsed"])
        for runner,exc in [(Runner(""),SearchMatchError),(Runner("...",ready=False),SearchMatchError),(Runner(RuntimeError("driver")),RuntimeError)]:
            with self.assertRaises(exc):judge_candidate(runner,ctx,image("red"),lambda:False)
        runner=Runner("unused")
        with self.assertRaises(InterruptedError):judge_candidate(runner,ctx,image("red"),lambda:True)
        self.assertEqual(runner.calls,[])
        with self.assertRaises(OSError):prepare_query("",b"bad jpg")
