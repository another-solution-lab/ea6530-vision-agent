"""Bind a fresh local model tool choice to a validated camera and task plan."""
import re

from task_plan import CREATE_TOOL, NO_ACTION, SCHEMA, validate_plan
from detection_rules import RULE_SCHEMA

SCENARIO = "visual_semantic"
SCENARIO_NAME = "画面语义检测"
SELECTED_REF = re.compile(
    r"(?:某个|某台)?(?:当前所选|当前选择|选中的|已选中的|已选择的|所选的|所选|已选中|已选|这台|这个)(?:的)?(?:摄像头|摄像机|镜头)"
)
UNKNOWN_CAMERA = re.compile(r"(?:为|给|在|用|对|到)([^，。；\s]{1,18}?)(?:摄像头|摄像机|镜头)")


def interpret_task(text, camera_id, cameras, intent_fn, existing_tasks=None, max_active=None):
    """The model proposes the visual condition; the application binds its arguments."""
    original = str(text or "").strip()
    cameras = [dict(row) for row in cameras]
    selected = next((row for row in cameras if str(row["id"]) == str(camera_id)), None)
    result = dict(original=original, executed=False, cache_hit=False,
                  model="InternVL3.5-1B", mode="not_run")
    plan = None

    def reply(reason, message, accept=False):
        result.update(original=original, decision="deploy" if accept else "reject", reason=reason)
        return dict(accepted=accept, camera_id=selected["id"] if selected and accept else None,
                    scenario=SCENARIO if accept else None, plan=plan if accept else None,
                    reply=message, interpretation=result)

    if not original or len(original) > 300:
        return reply("invalid_input", "请输入 1 到 300 字的任务指令。")
    if camera_id not in ("", None) and selected is None:
        return reply("unknown_camera", "所选摄像头已不可用，请重新选择。")
    remaining = SELECTED_REF.sub("摄像头", original) if selected else original
    matched = []
    for row in sorted(cameras, key=lambda r: -len(str(r["name"]))):
        name = str(row["name"]).strip()
        if name and name in remaining:
            matched.extend(r for r in cameras if r["name"] == row["name"])
            remaining = remaining.replace(name, "")
    if len(matched) > 1 or (matched and selected and str(matched[0]["id"]) != str(selected["id"])):
        return reply("ambiguous_camera", "指令与所选摄像头不一致，或涉及多台摄像头。请指定一台。")
    if matched:
        selected = matched[0]
    if not selected:
        return reply("missing_camera", "请先选择摄像头，或在指令中写出已配置的摄像头名称。")
    if UNKNOWN_CAMERA.search(remaining) and not matched:
        return reply("unknown_camera", "未能匹配指令中的摄像头名称，请从摄像头列表选择并核对。")
    for task in existing_tasks or ():
        if str(task.get("camera_id")) == str(selected["id"]):
            state = "已暂停，可在任务列表恢复" if not task.get("active") else "已在任务列表中"
            result.update(existing_task_id=task.get("id"), resolved_camera_id=selected["id"])
            return reply("already_exists", f'“{selected["name"]}”的检测任务{state}。')
    if max_active is not None and sum(bool(t.get("active")) for t in existing_tasks or ()) >= max_active:
        return reply("capacity_full", f"已启用 {max_active} 个检测任务。请先暂停一项，再创建新任务。")
    try:
        result = dict(intent_fn(original))
    except (OSError, TypeError, ValueError, RuntimeError, TimeoutError) as exc:
        result.update(mode="unavailable", error=str(exc)[:160])
    result.update(resolved_camera_id=selected["id"])
    if result.get('mode')=='rule_validation' and result.get('parser')=='application_rule_guard' and result.get('restriction'):
        return reply('unsupported_capability',str(result['restriction']))
    if not (result.get("executed") is True and result.get("mode") == "ea6530_npu"
            and result.get("cache_hit") is not True):
        return reply("model_unavailable", "本地 InternVL 尚未完成本次任务解析，请稍后重试。")
    if result.get("tool_schema") not in (SCHEMA,RULE_SCHEMA):
        return reply("invalid_tool_schema", "模型返回的任务格式无法执行，请重新描述画面条件。")
    if result.get("restriction"):
        return reply("unsupported_capability", str(result["restriction"]))
    if result.get("proposed_tool") == NO_ACTION:
        return reply("model_no_action", "InternVL 未提取到可执行的画面检测条件，请说明出现什么画面时需要提醒。")
    if result.get("proposed_tool") != CREATE_TOOL:
        return reply("model_did_not_select_create", "InternVL 尚未返回有效的检测任务，请重新描述画面条件。")
    try:
        plan = validate_plan(result.get("plan"))
        if (result['tool_schema']==RULE_SCHEMA) != (plan['version']==2):
            raise ValueError('任务工具与规则版本不一致')
    except (ValueError, TypeError) as exc:
        result["error"] = str(exc)
        return reply("invalid_task_plan", "模型生成的检测条件无法执行，请简化指令后重试。")
    result.update(model_scenario=SCENARIO, decision_basis=result.get('decision_basis',"internvl_tool_and_validated_arguments"),
                  tool_arguments={"camera_id": selected["id"], "plan": plan})
    reason='validated_user_task' if result.get('routing_source')=='validated_user_request' else 'model_selected_visual_task'
    return reply(reason, f'将为“{selected["name"]}”检测“{plan["condition"]}”。', True)
