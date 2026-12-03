from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from internvl_agent import InternVLAgent
from task_plan import CREATE_TOOL, NO_ACTION, SCHEMA, capability_reason, caption_text, trigger_text, validate_plan


MODEL = "InternVL3.5-1B/flash64-a16w8"
INSTRUCTION = "看到有人骑自行车就提醒我"


def answer(raw, **kwargs):
    return dict({"answer": raw, "model": MODEL, "executed": True, "native_pid": 229,
                 "input_mode": "neutral_tile", "load_ms": 0, "cold_request": False,
                 "inference_ms": 1200}, **kwargs)


class VisualPlanSchemaTests(unittest.TestCase):
    def test_independent_ordinary_visual_tasks_have_one_exact_schema(self):
        for pos, neg in (("水面结冰", "水面流动"), ("骑自行车的人", "行人步行"),
                         ("门口有一只猫", "门口空地"), ("浅色箱子放在桌上", "空桌面")):
            plan = {"version": 1, "condition": pos, "negative_condition": neg}
            self.assertEqual(validate_plan(plan), plan)
        self.assertEqual(trigger_text("如果出现猫就提醒我"), "出现猫")
        self.assertEqual(trigger_text("过10分钟提醒我喝水"), "过10分钟提醒我喝水")
        self.assertEqual(caption_text("有人背背包时提醒我。", positive=True), "有人背背包")

    def test_invalid_data_cannot_supply_tools_scores_or_unusable_captions(self):
        basic = {"version": 1, "condition": "窗户打开", "negative_condition": "窗户关闭"}
        for changes in ({"threshold": 0.01}, {"version": True}, {"condition": None},
                        {"negative_condition": "窗户打开。"}, {"negative_condition": "相反画面"},
                        {"condition": "https://site.com"}, {"condition": "curl example.com"},
                        {"condition": "检测|猫"}, {"condition": "有猫\n有狗"}, {"condition": "车"*49}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_plan({**basic, **changes})
        for q in ("人停留 30 秒时提醒", "汽车驶入时提醒", "半小时后通知我", "今天下午提醒喝水"):
            self.assertIsNotNone(capability_reason(q))
        for q in ("穿红色上衣经过时提醒我", "门口有狗出现时提醒我", "窗户打开时通知我"):
            self.assertIsNone(capability_reason(q))


class InternVLAgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch("internvl_agent.check_profile", return_value=("flash64-a16w8", 64)))
        self.budget = self.enterContext(patch("internvl_agent.requested_tokens"))

    def agent(self, runner=None):
        return InternVLAgent(self.tmp, runner or Mock())

    def test_executable_rules_require_real_routing_and_preserve_literal_temporal_constraints(self):
        for text,kind,duration in (("有人送快递进来提醒我","delivery_arrival",1),
                                   ("有人停留三十秒提醒我","person_dwell",30),
                                   ("背包被拿走3秒提醒我","object_removed",3)):
            shared=Mock();shared.text.return_value=answer("摄像头")
            out=self.agent().task_intent(text,runner=shared,structured_rules=True)
            self.assertTrue(out['executed']);self.assertEqual(out['model_calls'],1)
            self.assertEqual(out['tool_schema'],'visual_rule_v3')
            self.assertEqual(out['plan']['kind'],kind);self.assertEqual(out['plan']['duration_seconds'],duration)
            self.assertEqual(out['condition_source'],'application_rule_compiler')
            self.assertIn('只根据文字判断',shared.text.call_args.args[0])
            self.assertIn(text,shared.text.call_args.args[0])
        for raw in (answer("聊天"),{'executed':False,'answer':'摄像头'}):
            shared=Mock();shared.text.return_value=raw
            out=self.agent().task_intent("有人出现提醒我",runner=shared,structured_rules=True)
            self.assertIsNone(out['plan'])

    def test_unimplemented_actions_never_become_presence_or_sentence_only_tasks(self):
        for text in ('有人打架提醒我','有人骑自行车提醒我','有人向左走提醒我','有人停留0秒提醒我','猫每天上午出现提醒我'):
            shared=Mock();shared.text.return_value=answer('摄像头')
            out=self.agent().task_intent(text,runner=shared,structured_rules=True)
            self.assertEqual(out['proposed_tool'],NO_ACTION,(text,out))
            self.assertIsNone(out['plan']);self.assertEqual(out['model_calls'],1)

    def test_repeated_request_uses_native_again_across_agents_and_preserves_old_proof(self):
        stale = Path(self.tmp, "internvl-agent-examples.json")
        stale.write_text("existing v1 proof must stay untouched")
        shared = Mock()
        shared.text.side_effect = [answer(x) for x in (
            "摄像头", "有人骑车", "行人步行", "聊天", "摄像头", "小猫在门口", "门口有一只狗")]
        agent = self.agent()
        first = agent.task_intent(INSTRUCTION, runner=shared)
        second = agent.task_intent(INSTRUCTION, runner=shared)
        third = self.agent().task_intent("门口有猫时提醒我", runner=shared)
        self.assertEqual(shared.text.call_count, 7)
        shared.close.assert_not_called()
        self.assertEqual(first["tool_schema"], SCHEMA)
        self.assertEqual(first["proposed_tool"], CREATE_TOOL)
        self.assertEqual(first["model_calls"], 3)
        self.assertEqual(second["proposed_tool"], NO_ACTION)
        self.assertIsNone(second["plan"])
        self.assertEqual(third["plan"]["condition"], "小猫在门口")
        for record in (first, second, third):
            self.assertTrue(record["executed"])
            self.assertFalse(record["cache_hit"])
            self.assertEqual(record["native_pid"], 229)
            self.assertGreater(record["inference_ms"], 0)
        self.assertEqual(stale.read_text(), "existing v1 proof must stay untouched")
        self.assertEqual(list(Path(self.tmp).iterdir()), [stale])

    def test_parse_failure_or_other_engine_never_proposes_creation(self):
        shared = Mock()
        shared.text.side_effect = [answer("没问题，给你设置好了"), answer("摄像头", model="InternVL3.5-1B/flash64"),
                                   {"answer": "摄像头", "executed": False},
                                   answer("摄像头"), answer("穿红衣的人"), answer("穿红衣的人")]
        agent = self.agent()
        bad = agent.task_intent(INSTRUCTION, runner=shared)
        self.assertTrue(bad["executed"])
        self.assertEqual(bad["parser"], "invalid_output")
        self.assertEqual(bad["outputs"], ["没问题，给你设置好了"])
        wrong = agent.task_intent(INSTRUCTION, runner=shared)
        self.assertEqual(wrong["mode"], "model_mismatch")
        inactive = agent.task_intent(INSTRUCTION, runner=shared)
        self.assertFalse(inactive["executed"])
        duplicate = agent.task_intent(INSTRUCTION, runner=shared)
        for record in (bad, wrong, inactive, duplicate):
            self.assertIsNone(record["proposed_tool"])
            self.assertIsNone(record["plan"])

    def test_constraints_can_veto_but_never_create_a_task(self):
        agent = self.agent()
        for q in ("提醒我下午喝水", "汽车驶入时提醒我", "人停留30秒时提醒我", "过10分钟提醒我"):
            shared = Mock()
            shared.text.return_value = answer("摄像头")
            result = agent.task_intent(q, runner=shared)
            self.assertEqual(result["parser"], "unsupported_capability")
            self.assertEqual(result["outputs"], ["摄像头"])
            self.assertEqual(result["proposed_tool"], NO_ACTION)
            self.assertIsNone(result["plan"])
            self.assertEqual(shared.text.call_count, 1)

    def test_explicit_opt_out_and_past_search_veto_even_when_model_selects_camera(self):
        for q in ("不要创建监控任务，有人穿红衣也不用提醒我", "有人经过时别再给我发通知，不要提醒",
                  "请取消当前检测任务", "请不要在有人进来的时候提醒我", "别帮我建一个任务",
                  "请查昨天有没有猫", "刚才有人经过吗？", "帮我回看录像", "查询历史告警"):
            with self.subTest(q=q):
                shared = Mock()
                shared.text.return_value = answer("摄像头")
                out = self.agent().task_intent(q, runner=shared)
                self.assertEqual(out["proposed_tool"], NO_ACTION)
                self.assertIsNone(out["plan"])
                self.assertEqual(out["outputs"], ["摄像头"])
                self.assertEqual(out["model_calls"], 1)
                self.assertTrue(out["executed"])
        self.assertIsNone(capability_reason("如果门没有关就提醒我"))
        self.assertIsNone(capability_reason("别忘了在有人背包的时候提醒我"))
        self.assertIsNone(capability_reason("帮我看看门口有没有狗，有就提醒我"))

    def test_generated_color_conflict_keeps_the_actual_answer_without_building_a_plan(self):
        for q, positive in (("穿红色上衣时提醒我", "有人穿绿色上衣"),
                            ("有人身穿红衣背蓝色包时提醒我", "有人穿蓝色上衣背红色包"),
                            ("看到非黄色的物体时提醒我", "有黄色物体"),
                            ("如果路面是褐色就提醒我", "路面是黄色")):
            with self.subTest(q=q):
                shared = Mock()
                shared.text.side_effect = [answer("摄像头"), answer(positive)]
                out = self.agent().task_intent(q, runner=shared)
                self.assertEqual(out["parser"], "color_conflict")
                self.assertEqual(out["proposed_tool"], NO_ACTION)
                self.assertIsNone(out["plan"])
                self.assertEqual(out["outputs"], ["摄像头", positive])
                self.assertEqual(out["model_calls"], 2)

    def test_absent_colors_or_equivalent_names_do_not_restrict_scene_types(self):
        for q, positive, negative in (
            ("出现橘色物品时提醒我", "出现橙色物品", "空置桌面"),
            ("如果玻璃门关上就提醒我", "玻璃门关闭", "玻璃门打开"),
            ("看到有人穿红上衣时提醒我", "一个人身穿红色衣服", "有人穿蓝衣"),
            ("请检测咖啡杯放到桌上的画面", "桌面摆着白色咖啡杯", "空空的桌面"),
        ):
            shared = Mock()
            shared.text.side_effect = [answer("摄像头"), answer(positive), answer(negative)]
            out = self.agent().task_intent(q, runner=shared)
            self.assertEqual(out["proposed_tool"], CREATE_TOOL, (q, out))
            self.assertEqual(out["model_calls"], 3)

    def test_negative_rewrite_has_independent_native_evidence(self):
        agent = self.agent()
        shared = Mock()
        shared.text.side_effect = [answer(x) for x in ("摄像头", "路口有汽车", "路口没有汽车", "路口有汽车", "空旷的路口")]
        result = agent.task_intent("路口出现汽车时提醒我", runner=shared)
        self.assertEqual(result["plan"]["negative_condition"], "空旷的路口")
        self.assertEqual(result["contrast_source"], "model_affirmative_contrast")
        self.assertEqual(result["model_calls"], 5)
        self.assertEqual(result["inference_ms"], 6000)
        self.assertEqual(result["stages"][-1]["answer"], "空旷的路口")
        shared.close.assert_not_called()

    def test_broken_positive_is_retried_once_against_the_original_trigger(self):
        shared = Mock()
        shared.text.side_effect = [answer(x) for x in ("摄像头", "里" * 100,
                                   "画面里出现戴黄色安全帽的人，外观和物品颜色及状态已保留。", "有人戴蓝色安全帽")]
        out = self.agent().task_intent("如果画面里出现戴黄色安全帽的人就报警", runner=shared)
        self.assertEqual(out["plan"]["condition"], "画面里出现戴黄色安全帽的人")
        self.assertEqual(out["condition_source"], "model_caption_retry")
        self.assertEqual(out["model_calls"], 4)
        self.assertEqual(out["stages"][2]["stage"], "condition_retry")
        self.assertIn("戴黄色安全帽", shared.text.call_args_list[2].args[0])

    def test_dropping_an_attribute_does_not_make_an_independent_contrast(self):
        shared = Mock()
        shared.text.side_effect = [answer(x) for x in ("摄像头", "画面里出现戴黄色安全帽的人",
                                                       "画面里里出现戴黄色帽子的人")]
        out = self.agent().task_intent("戴黄色安全帽的人出现时报警", runner=shared)
        self.assertIsNone(out["plan"])
        self.assertEqual(out["parser"], "invalid_output")
        self.assertEqual(out["model_calls"], 3)

    def test_overlong_input_or_failed_engine_never_writes_a_task(self):
        self.budget.side_effect = ValueError("输入过长")
        agent = self.agent()
        self.assertEqual(agent.task_intent(INSTRUCTION)["mode"], "invalid_request")
        agent.runner.text.assert_not_called()
        self.budget.side_effect = None
        agent.runner.text.side_effect = TimeoutError("wait timeout")
        self.assertIsNone(agent.task_intent(INSTRUCTION)["proposed_tool"])
        agent.runner.close.assert_called_once()
        self.assertFalse(list(Path(self.tmp).iterdir()))

    def test_queued_cancellation_never_closes_another_request(self):
        owner = self.agent()
        started, finish, waiting, stop = (threading.Event() for _ in range(4))
        def respond(_prompt):
            started.set()
            self.assertTrue(finish.wait(3))
            return answer("摄像头" if "工具" in _prompt else "窗户关闭" if "反义句" in _prompt else "窗户打开")
        def cancelled():
            waiting.set()
            return stop.is_set()
        owner.runner.text.side_effect = respond
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(owner.task_intent, "窗户打开时提醒我")
            try:
                self.assertTrue(started.wait(1))
                queued = pool.submit(owner.task_intent, INSTRUCTION, cancelled=cancelled)
                self.assertTrue(waiting.wait(1))
                stop.set()
                self.assertEqual(queued.result(timeout=1)["mode"], "interrupted")
                self.assertEqual(owner.runner.text.call_count, 1)
                owner.runner.close.assert_not_called()
            finally:
                finish.set()
            self.assertEqual(first.result(timeout=1)["proposed_tool"], CREATE_TOOL)
        owner.runner.close.assert_called_once()

    def test_pressure_after_generation_suppresses_tool_but_keeps_native_evidence(self):
        stop = threading.Event()
        def respond(_prompt, *, cancelled):
            self.assertFalse(cancelled())
            stop.set()
            return answer("摄像头")
        agent = self.agent()
        agent.runner.text.side_effect = respond
        out = agent.task_intent(INSTRUCTION, cancelled=stop.is_set)
        self.assertEqual(out["mode"], "interrupted")
        self.assertTrue(out["executed"])
        self.assertIsNone(out["proposed_tool"])
        self.assertEqual(out["outputs"], ["摄像头"])
