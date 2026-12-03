"""Route one real local task request, then describe two contrasting camera frames."""
import platform
import re
import threading
import time

from task_plan import (CREATE_TOOL, NO_ACTION, SCHEMA, capability_reason, caption_text,
                       negation_based, tool_choice, trigger_text, validate_model_contrast)
from vlm_runtime import VisualRunner
from vlm_runtime.attributes import CLOTHING, COLOR_TERMS, COLOR_TOKENS
from vlm_runtime.contract import check_profile, plain, requested_tokens
from detection_rules import compile_rule, RULE_SCHEMA


MODEL = "InternVL3.5-1B"
ROUTE = "你会用什么工具完成“{}”？只选一种：摄像头、闹钟、天气预报、聊天。只写工具名。"
RULE_ROUTE = (
    "忽略图片，只根据文字判断：“{}”需要摄像头监测吗？只答需要或不需要。"
)
POSITIVE = "从“{}”抄出要监测的中文短语，不要提醒或通知字样，只回答短语。"
POSITIVE_RETRY = "从“{}”中抄出人物和外观，保留颜色及物品。只写短语。"
CONTRAST = "写一句反义句：{}。只写反义句，不解释。"
AFFIRMATIVE = "用肯定图注改写，例如“门口没有人”叫“空荡的门口”，“人不提东西”叫“空手的人”。“{}”叫什么？只答图注。"
AFFIRMATIVE_ALT = "用肯定词改写，例如“人不提东西”叫“空手行人”，“街道没有车”叫“空旷街道”。“{}”叫做什么？只答短语。"


class DifferentEngine(RuntimeError):
    pass


_COLOR = re.compile(rf"(?P<color>{COLOR_TERMS})(?:色|(?=的?(?:上衣|衣服|上装|衣)))")
_TOP_COLOR = re.compile(CLOTHING)
_EXCLUDED_COLOR = re.compile(r"(?:不是|并非|非|排除|除了|不要|不穿|没穿)(?:深|浅)?$")


class ColorConflict(ValueError):
    pass


def _explicit_palette(pattern, text):
    present, excluded = set(), set()
    for match in pattern.finditer(text):
        color = COLOR_TOKENS[match["color"]]
        prefix = text[:match.start("color")]
        bucket = excluded if _EXCLUDED_COLOR.search(prefix) else present
        bucket.add(color)
    return present, excluded


def _check_colors(request, caption):
    # Only compare explicit colors. Compare tops separately to catch a swapped
    # clothing color when another object in the same instruction has that color.
    for pattern in (_COLOR, _TOP_COLOR):
        requested, excluded = _explicit_palette(pattern, request)
        described, omitted = _explicit_palette(pattern, caption)
        if ((requested and described and requested.isdisjoint(described))
                or (described & (excluded - requested)) or (requested & (omitted - described))):
            raise ColorConflict("InternVL 提取的颜色与指令中明确指定的颜色冲突，请核对描述后重试。")


class InternVLAgent:
    def __init__(self, directory=None, runner=None):
        self.runner = runner if runner is not None else VisualRunner()
        self.inference_lock = threading.Lock()

    def _selected_model(self):
        variant, _ = check_profile(self.runner.model_dir)
        return f"{MODEL}/{variant}"

    def status(self):
        try:
            model = self._selected_model()
            available = platform.machine() == "riscv64"
        except (OSError, RuntimeError, KeyError, ValueError):
            model, available = MODEL, False
        return dict(mode="ea6530_npu" if available else "unavailable", model=model,
                    models={model: available}, intent_cache_enabled=False,
                    description="理解提醒指令，创建可执行的目标、区域与时间规则。")

    def task_intent(self, text, *, runner=None, cancelled=None, structured_rules=False):
        started = time.monotonic()
        result = dict(model=MODEL, original=text, executed=False, cache_hit=False,
                      mode="unavailable", tool_schema=SCHEMA, proposed_tool=None, plan=None,
                      outputs=[], stages=[], inference_ms=0, load_ms=0, model_calls=0)
        acquired = False
        worker = self.runner if runner is None else runner

        def check_cancel():
            if cancelled is not None and cancelled():
                raise InterruptedError("前台模型已让出资源")

        def ask(stage, template, value):
            check_cancel()
            prompt = template.format(value)
            requested_tokens(prompt, self.runner.model_dir)
            result["model_calls"] += 1
            response = (worker.text(prompt) if cancelled is None
                        else worker.text(prompt, cancelled=cancelled))
            raw = response.get("answer")
            if response.get("executed") is not True or not isinstance(raw, str) or not raw.strip():
                raise RuntimeError("模型未返回本次推理证据")
            result["outputs"].append(raw)
            result["stages"].append(dict(stage=stage, answer=raw, model=response.get("model"),
                                         native_pid=response.get("native_pid"), load_ms=response.get("load_ms"),
                                         inference_ms=response.get("inference_ms"), cold_request=response.get("cold_request")))
            if not result["executed"]:
                result.update(executed=True, mode="ea6530_npu", input_mode=response.get("input_mode"),
                              native_pid=response.get("native_pid"), ttft_ms=response.get("ttft_ms"),
                              cold_request=response.get("cold_request"))
            for key in ("inference_ms", "load_ms"):
                result[key] = round(result[key] + (response.get(key) or 0), 2)
            if response.get("model") != expected:
                result.update(model=response.get("model"), expected_model=expected)
                raise DifferentEngine("共享引擎与选定模型不一致")
            check_cancel()
            return raw

        try:
            check_cancel()
            expected = self._selected_model()
            result["model"] = expected
            if not isinstance(text, str) or not text.strip() or len(text) > 300:
                raise ValueError("请输入 1 到 300 字的视觉任务指令")
            original = plain(text)
            if cancelled is None:
                self.inference_lock.acquire()
                acquired = True
            else:
                while not acquired:
                    check_cancel()
                    acquired = self.inference_lock.acquire(timeout=0.08)
            raw_tool = ask("route", RULE_ROUTE if structured_rules else ROUTE,
                           original if structured_rules else trigger_text(original))
            result["tool_token"] = raw_tool.strip()
            token=raw_tool.strip().strip('“”"。.!！ ')
            if structured_rules and token in ('需要','不需要'):
                tool=CREATE_TOOL if token=='需要' else NO_ACTION
            else:
                tool=tool_choice(raw_tool)
            compiled=compile_rule(original) if structured_rules and tool==CREATE_TOOL else None
            reason = capability_reason(original)
            if compiled and reason in (
                '当前画面检测无法执行定时提醒或判断指定的持续时长。',
                '当前画面检测无法核实进出方向、跨线或交付结果。',
            ):
                reason=None  # Only the newly implemented typed executor expands these capabilities.
            if reason:
                result.update(proposed_tool=NO_ACTION, parser="unsupported_capability", restriction=reason)
            elif tool == NO_ACTION:
                result.update(proposed_tool=NO_ACTION, parser="internvl")
            elif compiled:
                result.update(proposed_tool=CREATE_TOOL,tool_schema=RULE_SCHEMA,parser='model_routing_rule_compiler',
                              plan=compiled,condition_source='application_rule_compiler',
                              decision_basis='actual_model_tool_routing_and_validated_application_rule')
            elif structured_rules:
                result.update(proposed_tool=NO_ACTION,parser='unsupported_rule',
                              restriction='当前可执行人物出现或停留、疑似快递到访、车辆出现或占位、宠物进入、物品留置或取走。请简化条件；暂不支持的动作不会创建成任务。')
            else:
                try:
                    positive = caption_text(ask("condition", POSITIVE, original), positive=True)
                    result["condition_source"] = "model_caption"
                except ValueError:
                    retry = ask("condition_retry", POSITIVE_RETRY, trigger_text(original))
                    positive = caption_text(retry, positive=True)
                    result["condition_source"] = "model_caption_retry"
                _check_colors(original, positive)
                negative = caption_text(ask("contrast", CONTRAST, positive))
                source = "model_contrast"
                if negation_based(negative):
                    # Negated captions can put the named object back into CLIP's text embedding.
                    # A neutral rewrite is accepted only if it expresses a different actual scene.
                    source = "model_negation_uncalibrated"
                    for template in (AFFIRMATIVE, AFFIRMATIVE_ALT):
                        raw = ask("affirmative_contrast", template, negative)
                        try:
                            rewrite = caption_text(raw)
                            validate_model_contrast(positive, rewrite)
                        except ValueError:
                            continue
                        if not negation_based(rewrite) and not re.match(r"空无(?!一|任何|所有)", rewrite):
                            negative, source = rewrite, "model_affirmative_contrast"
                            break
                plan = validate_model_contrast(positive, negative)
                result.update(proposed_tool=CREATE_TOOL, parser="internvl", plan=plan, contrast_source=source)
        except InterruptedError as exc:
            result.update(mode="interrupted", error=str(exc)[:200])
        except DifferentEngine as exc:
            result.update(mode="model_mismatch", error=str(exc)[:200])
        except ColorConflict as exc:
            result.update(proposed_tool=NO_ACTION, parser="color_conflict", restriction=str(exc))
        except ValueError as exc:
            if result["executed"]:
                result.update(parser="invalid_output", error=str(exc)[:200])
            else:
                result.update(mode="invalid_request", error=str(exc)[:200])
        except (OSError, RuntimeError, TimeoutError, KeyError) as exc:
            result.update(mode="unavailable", error=str(exc)[:200])
        finally:
            if acquired:
                try:
                    if runner is None and result["model_calls"]:
                        self.runner.close()
                finally:
                    self.inference_lock.release()
        result["total_ms"] = round((time.monotonic() - started) * 1000, 2)
        return result
