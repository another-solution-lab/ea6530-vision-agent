import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from dialogue_task import interpret_task, SCENARIO
from language_backend import TASK_SYSTEM, TASK_TOOLS
from language_runtime.task_proof import EXAMPLES, file_stats, fingerprint, prompt_identity, verified_examples
from camera_registry import Registry


class TaskAdmissionTests(unittest.TestCase):
    def test_checkpoint_survives_pause_and_restart_but_not_task_replacement(self):
        from detection_rules import compile_rule
        with tempfile.TemporaryDirectory() as d:
            reg=Registry(Path(d));cid=reg.add('门口','rtsp://127.0.0.1/test','tcp',{'codec':'h264'})
            plan=compile_rule('有人出现提醒我')
            reg.set_task(cid,True,'有人出现提醒我',plan=plan)
            checkpoint={'latched':True,'notification_time':1000}
            reg.rule_checkpoint(cid,plan,checkpoint)
            reg.set_task(cid,False)
            reg=Registry(Path(d));self.assertEqual(reg.rule_checkpoint(cid,plan),checkpoint)
            reg.set_task(cid,True)
            self.assertEqual(reg.rule_checkpoint(cid,plan),checkpoint)
            reg.delete_task(cid);self.assertIsNone(reg.rule_checkpoint(cid,plan))
            reg.rule_checkpoint(cid,plan,checkpoint)
            self.assertIsNone(reg.rule_checkpoint(cid,plan))
            reg.set_task(cid,True,'有人出现提醒我',plan=plan)
            self.assertIsNone(reg.rule_checkpoint(cid,plan))

    def test_resume_observes_capacity_without_changing_the_paused_rule(self):
        with tempfile.TemporaryDirectory() as d:
            reg = Registry(Path(d))
            ids = [reg.add(str(i), f"rtsp://127.0.0.1/test{i}", "tcp", {"codec": "h264"})
                   for i in range(5)]
            for cid in ids[:4]:
                reg.set_task(cid, True, "original", limit=4)
            reg.set_task(ids[0], False, limit=4)
            reg.set_task(ids[4], True, "other", limit=4)
            with self.assertRaises(ValueError):
                reg.set_task(ids[0], True, limit=4)
            self.assertEqual((reg.get(ids[0])["task"], reg.get(ids[0])["instruction"]), (0, "original"))
            reg.set_task(ids[4], False, limit=4)
            reg.set_task(ids[0], True, limit=4)
            self.assertEqual(sum(row["task"] for row in reg.all()), 4)

    def test_duplicate_paused_and_fifth_never_invoke_model(self):
        cameras = [dict(name="摄像头" + str(i), id=str(i)) for i in range(6)]
        tasks = [dict(camera_id=str(i), id=str(i), scenario=SCENARIO, active=i < 4) for i in range(5)]
        infer = Mock(side_effect=AssertionError("unexpected model invocation"))
        for cid, reason in (("0", "already_exists"), ("4", "already_exists"), ("5", "capacity_full")):
            got = interpret_task(EXAMPLES[0], cid, cameras, infer, existing_tasks=tasks, max_active=4)
            self.assertFalse(got["accepted"])
            self.assertEqual(got["interpretation"]["reason"], reason)
        self.assertFalse(tasks[4]["active"])
        infer.assert_not_called()

    def test_stale_models_prompts_and_unrelated_wording(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            model = folder / "engine.json"
            for name in ("worker.py", "acuity.py", "engine.json"):
                (folder / name).write_text("test")
            manifest = {"engine.json": "fixture hash"}
            (folder / "board_sha256.json").write_text(json.dumps({"qwen": manifest}))
            b = SimpleNamespace(mode="board", cache_enabled=True, _source=lambda: model)
            text = EXAMPLES[0]
            valid = dict(original=text, tool_schema="parcel_tool_v1", prompt_context="",
                         executed=True, mode="ea6530_npu", outputs=["1"], proposed_tool="create_parcel_task")
            proof = dict(results={text:valid}, model_sha256=fingerprint(manifest),
                         verified_file_stats=file_stats(folder,manifest),
                         prompt_sha256=prompt_identity(folder,TASK_SYSTEM,TASK_TOOLS))
            (folder / "task_proofs.json").write_text(json.dumps(proof))
            out = verified_examples(b,folder,TASK_SYSTEM,TASK_TOOLS)
            self.assertEqual(out.get(text),valid)
            self.assertNotIn(text+"呀",out)
            self.assertFalse(verified_examples(b,folder,TASK_SYSTEM+"!",TASK_TOOLS))
            model.write_text("replaced model")
            self.assertFalse(verified_examples(b,folder,TASK_SYSTEM,TASK_TOOLS))
