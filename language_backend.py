"""Local Qwen3-0.6B intent parsing and structured event summaries."""
from collections import OrderedDict
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
from language_runtime.task_proof import EXAMPLES, task_prompt, verified_examples

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
MODEL = 'Qwen3-0.6B'
TASK_SYSTEM = '你给摄像头选择工具。1=设置快递到达、送件或人拿箱子的持续检测提醒。0=查询记录、问当前情况、取消或其他任务。只输出1或0。'
TASK_TOOLS = {'1': 'create_parcel_task', '0': 'no_action'}
BOARD_BUNDLE = Path('/root/workspace/ea6530-llm/qwen3_0_6b_20261124/deployment/fp16_ctx128_cache512')
MODEL_LOCK = threading.Lock()
ALERT = re.compile(r'告警|报警|提醒|通知|触发|监测|监控到|预警')
REQUEST_ALERT = re.compile(r'(?:提醒|通知)我[。！!\s]*$|(?:就|则|自动|立刻|立即)(?:报警|告警|预警)|(?:设置|创建|新增|开启|添加).{0,20}(?:告警|报警|提醒|规则)')
REQUEST_SEARCH = re.compile(r'^(?:请|帮我|我想|我要)*(?:搜索|查询|查找|找出|看看|回放|查看)')
PERIODS = [('hour', r'(?:最近|过去|近)(?:的)?(?:一|1)(?:个)?小时(?:内)?'),
           ('yesterday', r'昨天|昨日'), ('today', r'今天|今日')]
HOLD = re.compile(r'(?:持续(?:时间)?|停留(?:时间)?|连续|至少|超过|长达)\s*(?:达到|超过|至少)?\s*(\d+(?:\.\d+)?|[一二两三四五六七八九十百]+)\s*秒(?:钟)?')


SUMMARY_VERSION = 2
SUMMARY_SYSTEM = '依据四个字段写一句话，保留全部数值与状态。'
SUMMARY_STATES = {'confirmed': '已确认', 'pending': '待确认', 'filtered': '已过滤误报'}
STATE_ALIASES = {'已确认': ('已确认', '已成立'), '待确认': ('待确认', '尚待确认', '尚未确认'),
                 '已过滤误报': ('已过滤误报', '已作为误报过滤', '已判定为误报')}
# The generated sentence may rearrange these factual expressions. Extra scene
# details, numbers, alternative verdicts and causes force a record-based summary.
SUMMARY_WORDS = re.compile('规则名称|告警规则|监控规则|画面|时长|持续时间|持续了|持续|命中数|命中了|共命中|命中|帧数|'
                           '最终判定为|最终判定|判定为|判定|最终状态为|最终状态|状态为|状态|结论为|'
                           '该规则|规则|候选|事件|结果|最终|共计|一共|共有|有|共|在|内|的|为|已|被|约|记录显示|'
                           r'和|且|[，。；：、,.;:!！“”‘’「」《》【】()（）"\s]+')


def check_summary(text, label, state, hits, duration):
    if not text or not label or label not in text or state not in STATE_ALIASES:
        return False
    rest = text.replace(label, '')
    if state != '已确认' and not any(word in rest for word in ('规则', '告警', '候选')):
        return False
    for alias in sorted(STATE_ALIASES[state], key=len, reverse=True):
        if alias in rest:
            rest = rest.replace(alias, '')
            break
    else:
        return False
    for unit, expected in (('帧', hits), ('秒', duration)):
        matches = list(re.finditer(r'(?<![\d.])(\d+(?:\.\d+)?)\s*' + unit, rest))
        if expected is None:
            if matches:
                return False
        elif not matches or any(float(m[1]) != expected for m in matches):
            return False
        for match in reversed(matches):
            rest = rest[:match.start()] + rest[match.end():]
    return not SUMMARY_WORDS.sub('', rest)


def seconds_value(value):
    if re.match(r'^\d', value):
        return float(value)
    digits = {'一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5,
              '六': 6, '七': 7, '八': 8, '九': 9}
    total, last = 0, 0
    for char in value:
        if char in digits:
            last = digits[char]
        else:
            total += (last or 1) * (100 if char == '百' else 10)
            last = 0
    return total + last


def compact(text, size):
    text = str(text or '').strip()
    return re.sub(r'<[|][^<>]{1,40}[|]>', '', text).replace('<image>', '')[:size]


def fallback_semantic(text):
    value = re.sub(r'^(请|帮我|麻烦|我想|我要|给我|设置|找一找|查找|查询|搜索|找出|找|看看|看一下|回放|如果|当)+', '', text)
    value = re.sub(r'(的时候|时|就)?(请)?(提醒|通知|告警|报警)(我)?[。！!]*$', '', value)
    value = re.sub(r'(的)?(录像|视频|画面|片段|照片)[。？！!?]*$', '', value)
    return value.strip(' ，。！？的') or text


class LanguageBackend:
    def __init__(self, mode=None):
        default = 'board' if platform.machine().lower() == 'riscv64' else 'reference'
        self.mode = mode or os.environ.get('EA_LANGUAGE_MODE', default)
        if self.mode not in ('reference', 'board'):
            raise ValueError('EA_LANGUAGE_MODE 取值为 reference 或 board')
        self.runtime = ('mac_cpu_reference' if platform.system() == 'Darwin' else 'cpu_reference') if self.mode == 'reference' else 'ea6530_npu'

        self.cache_enabled = os.environ.get('EA_QWEN_INTENT_CACHE', '1').lower() not in ('0', 'off', 'false')
        self.cache = OrderedDict()
        self.cache_lock = threading.Lock()

    def verified_task_intent(self, text):
        """Exact instructions only; verify the installed identity before each use."""
        start = time.monotonic()
        original = str(text).strip()
        if original not in EXAMPLES:
            return None
        found = verified_examples(self, HERE / 'language_runtime', TASK_SYSTEM, TASK_TOOLS).get(original)
        if found is None:
            return None
        return dict(found, executed=False, cache_hit=True, mode='verified_board_example',
                    origin_mode=found['mode'], origin_total_ms=found['total_ms'],
                    origin_load_ms=found['load_ms'], origin_inference_ms=found['inference_ms'],
                    load_ms=0, inference_ms=0, queue_ms=0, total_ms=round((time.monotonic()-start)*1000,2))

    def _source(self):
        if self.mode == 'board':
            bundled = HERE / 'models/qwen/engine.json'
            default = bundled if bundled.exists() else BOARD_BUNDLE / 'engine.json'
            key = 'EA_QWEN_ENGINE'
        else:
            default = WORKSPACE / 'benchmarks/qwen3-0.6b-ea6530-20261124/source/hf_snapshot'
            key = 'EA_QWEN_SNAPSHOT'
        return Path(os.environ.get(key, default)).expanduser().resolve()

    def status(self):
        src = self._source()
        if self.mode == 'reference':
            available = all((src / name).is_file() for name in ('config.json', 'tokenizer.json', 'model.safetensors'))
        else:
            try:
                config = json.loads(src.read_text())
                required = [v for k, v in config.items() if k.endswith('_file') and isinstance(v, str)]
                available = bool(config.get('alm_file')) and all((src.parent / n).is_file() for n in required)
            except (OSError, ValueError, AttributeError):
                available = False
        return {'mode': self.runtime, 'models': {MODEL: available}, 'intent_cache_enabled': self.cache_enabled}

    def _infer(self, system, prompt):
        started = time.monotonic()
        result = {'model': MODEL, 'mode': self.runtime, 'executed': False}
        try:
            src = self._source()
            if not src.exists():
                raise RuntimeError('模型路径不存在：' + str(src))
            executable = sys.executable
            env = os.environ.copy()
            if self.mode == 'reference':
                exe = WORKSPACE / 'work/semantic-demo-reference/.venv/bin/python'
                executable = os.environ.get('EA_REFERENCE_PYTHON', str(exe) if exe.exists() else sys.executable)
                env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
            else:
                env['LD_LIBRARY_PATH'] = '/usr/local/lib:' + env.get('LD_LIBRARY_PATH', '')
            request = dict(source=str(src), mode=self.mode, system=system, prompt=prompt)
            with MODEL_LOCK, tempfile.TemporaryDirectory(prefix='semantic-language-') as temp:
                admitted = time.monotonic()
                reply = Path(temp) / 'reply.json'
                proc = subprocess.run([executable, str(HERE/'language_runtime/worker.py'), str(reply)],
                                      input=json.dumps(request), text=True, env=env, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.PIPE, timeout=150)
                if not reply.exists():
                    reason = ' '.join(proc.stderr.splitlines()[-2:])[:300]
                    raise RuntimeError(f'推理进程退出 {proc.returncode} {reason}')
                data = json.loads(reply.read_text())
                if data.get('error'):
                    raise RuntimeError(data['error'])
                result.update(data, executed=True, queue_ms=round(1000*(admitted-started), 1))
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            result.update(error=str(exc), attempted_mode=result['mode'], mode='unavailable')
        result['total_ms'] = round(1000*(time.monotonic()-started), 1)
        return result

    def intent(self, text):
        return self._cached_parse(text, 'intent', self._parse_intent)

    def task_intent(self, text):
        """Ask Qwen to select a single registered tool for a camera instruction."""
        return self._cached_parse(text, 'parcel_tool_v1', self._parse_task)

    def _parse_task(self, original):
        # A request to inspect a camera on the deployment form means continuous
        # observation. One-off or historical checks are rejected by the caller.
        context, prompt = task_prompt(original)
        result = self._infer(TASK_SYSTEM, prompt)
        raw = (result.get('outputs') or [''])[0].strip()
        tool = TASK_TOOLS.get(raw)
        result.update(original=original, proposed_tool=tool, parser='qwen' if tool else 'invalid_output',
                      prompt_context=context, tool_schema='parcel_tool_v1')
        return result

    def _cached_parse(self, text, namespace, parse):
        if len(str(text or '')) > 300:
            raise ValueError('指令最多 300 字')
        original = compact(text, 300)
        if not self.cache_enabled:
            result = parse(original)
            result['cache_hit'] = False
            return result
        # A single admission lock coalesces duplicate requests. Cache only a successful
        # model-derived parse. Periods remain relative and are resolved by the query.
        started = time.monotonic()
        with self.cache_lock:
            cache_key = (str(self._source()), namespace, original)
            cached = self.cache.get(cache_key)
            if cached is not None:
                self.cache.move_to_end(cache_key)
                result = deepcopy(cached)
                result.update(cache_hit=True, executed=False, mode='intent_cache', origin_mode=cached['mode'],
                              origin_total_ms=cached['total_ms'], origin_load_ms=cached['load_ms'],
                              origin_inference_ms=cached['inference_ms'], load_ms=0, inference_ms=0,
                              queue_ms=round((time.monotonic()-started)*1000, 2),
                              total_ms=round((time.monotonic()-started)*1000, 2))
                return result
            result = parse(original)
            result['cache_hit'] = False
            if result['executed'] and result['parser'] in ('qwen', 'qwen+rules'):
                self.cache[cache_key] = deepcopy(result)
                if len(self.cache) > 32:
                    self.cache.popitem(last=False)
            return result

    def _parse_intent(self, original):
        text = original
        period = ''
        for name, pattern in PERIODS:
            if re.search(pattern, text):
                period, text = name, re.sub(pattern, '', text)
                break
        hold = HOLD.search(text)
        seconds = seconds_value(hold.group(1)) if hold else None
        if hold:
            text = (text[:hold.start()]+text[hold.end():]).replace('，时', '时')
        if not text:
            raise ValueError('请补充要检索或告警的画面内容')
        # One call yields the intent and a visual phrase. Extra conditions stay in the original instruction.
        result = self._infer('你为监控系统解析指令。输出格式：查询|画面目标 或 告警|画面目标。目标保留原词。只输出一行。',
                             '找出门口的快递员 → 查询|门口的快递员\n有人骑自行车时提醒我 → 告警|有人骑自行车\n' + text + ' →')
        match = re.fullmatch(r'\s*(查询|告警)\s*[|｜]\s*([^|｜\n]{1,80})\s*', (result.get('outputs') or [''])[0])
        heuristic_task = 'alert' if ALERT.search(text) else 'search'
        task = ('alert' if match.group(1) == '告警' else 'search') if match else heuristic_task
        if match:
            phrase = match.group(2).strip('「」“”"。 ')
        if match and phrase and phrase in text:
            result.update(task=task, semantic=phrase, parser='qwen')
        else:
            result.update(task=task, semantic=fallback_semantic(text), parser='qwen+rules' if match else 'rules')
        explicit = 'alert' if REQUEST_ALERT.search(text) else 'search' if REQUEST_SEARCH.search(text) else None
        if explicit and result['task'] != explicit:
            result.update(task=explicit, parser='qwen+rules' if result['executed'] else 'rules')
        result.update(original=original, period=period, seconds=seconds)
        return result

    def describe(self, evidence):
        label = compact(evidence.get('semantic') or evidence.get('label') or evidence.get('rule'), 160)
        key = compact(evidence.get('status') or evidence.get('state'), 18)
        state = SUMMARY_STATES.get(key, key)
        hits = evidence.get('hits', evidence.get('frames'))
        hits = hits if type(hits) is int and hits >= 0 else None
        duration = evidence.get('duration')
        duration = round(duration, 2) if isinstance(duration, (float, int)) and math.isfinite(duration) and duration >= 0 else None
        pieces = ['规则：' + label] if label else []
        observation = (f'{duration:g}秒内' if duration is not None else '') + (f'命中{hits}帧' if hits is not None else '')
        if observation:
            pieces.append(observation)
        if state:
            pieces.append(state)
        facts = '；'.join(pieces) + '。'
        if len(label) > 32:
            # The current board bundle has a 128-token prefill. Keep the complete
            # title in the evidence instead of silently abbreviating long rule names.
            result = {'model': MODEL, 'mode': 'record_only', 'executed': False,
                      'reason': '规则名称较长，保留完整原记录', 'total_ms': 0}
        else:
            result = self._infer(SUMMARY_SYSTEM, facts)
        text = (result.get('outputs') or [''])[0]
        accepted = check_summary(text, label, state, hits, duration)
        result.update(description=text if accepted else facts, source='qwen' if accepted else 'event_record',
                      summary_version=SUMMARY_VERSION, facts_verified=accepted,
                      summary_facts=dict(rule=label, status=state, hits=hits, duration_seconds=duration))
        return result
