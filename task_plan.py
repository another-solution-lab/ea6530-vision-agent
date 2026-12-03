"""Schema shared by the local task Agent, camera registry and CLIP detector."""
import re
import unicodedata


SCHEMA = "visual_task_v2"
CREATE_TOOL = "create_visual_task"
NO_ACTION = "no_action"
_FIELDS = {"version", "condition", "negative_condition"}
# Both fields are captions passed to the CLIP text encoder. Allow short natural
# descriptions, including acronyms/numbers, but no template tokens or commands.
_CAPTION = re.compile(r"[\w ，、。,.’'（）()·-]+\Z", re.UNICODE)
_LINK_OR_COMMAND = re.compile(
    r"\b(?:https?[:.]|www\.|[a-z0-9-]+\.(?:com|net|org|cn)\b)|"
    r"^(?:sudo|rm|bash|sh|curl|wget|powershell|cmd|python[0-9.]*)\s+", re.IGNORECASE,
)
_PLACEHOLDERS = {
    "检测", "不执行", "是", "否", "无", "正常", "异常", "其他", "未知", "无关",
    "有", "没有", "目标", "反例", "条件", "场景", "画面", "可见条件", "正例", "反例短句",
    "目标画面", "反例画面", "相反画面", "对照画面", "正常画面", "异常画面",
    "相反情况", "不符合条件", "符合条件", "未检测到目标", "检测到目标", "没有目标",
    "监控提醒", "监控画面", "只写短语", "空场景", "condition", "negativecondition", "target", "negative", "none", "null",
}


def _caption(value):
    if not isinstance(value, str) or any(not c.isprintable() for c in value):
        raise ValueError("任务条件需为单行可见文字")
    line = unicodedata.normalize("NFKC", value).strip().rstrip("。.").strip()
    compact = "".join(c for c in line.casefold() if c.isalnum())
    if (not 1 <= len(line) <= 48 or not _CAPTION.fullmatch(line)
            or "_" in line or _LINK_OR_COMMAND.search(line) or re.search(r"(.{2,8})\1\1", line)
            or not any(c.isalpha() for c in line)
            or (len(set(compact)) < 2 and (len(line) != 1 or ord(line) < 0x3400)) or compact in _PLACEHOLDERS):
        raise ValueError("任务条件需为具体可见的简短画面描述")
    return line, compact


def validate_plan(plan):
    """Return a normalized v1 plan or raise ValueError before persistence/encoding."""
    if isinstance(plan, dict) and type(plan.get('version')) is int and plan['version']==2:
        from detection_rules import validate_rule
        return validate_rule(plan)
    if not isinstance(plan, dict) or set(plan) != _FIELDS:
        raise ValueError("任务计划仅接受版本、检测条件和反例")
    if type(plan["version"]) is not int or plan["version"] != 1:
        raise ValueError("任务计划版本无效")
    condition, positive = _caption(plan["condition"])
    negative_condition, negative = _caption(plan["negative_condition"])
    if positive == negative:
        raise ValueError("目标和反例需描述不同的画面")
    return {"version": 1, "condition": condition, "negative_condition": negative_condition}


_TIME = re.compile(
    r"(?:[0-9０-９零〇一二两三四五六七八九十百千万半几]+\s*(?:秒|分钟|小时|钟头|刻钟|天后|点钟|点半)|"
    r"(?:凌晨|早上|早晨|上午|中午|下午|傍晚|晚上|明天|明早|后天|定时|闹钟|倒计时|每隔)|"
    r"[0-2]?\d[:：][0-5]\d|持续|连续|停留|滞留|徘徊|反复)"
)
_DIRECTION = re.compile(
    r"驶[入出进]|[开走跑]进|走出|开出|进入|离开|进门|出门|越线|跨线|过线|逆行|左转|右转|"
    r"向[左右东西南北]|从.{0,8}(?:往|到|向).{0,8}(?:走|开|跑|移动)|签收|送达成功"
)
_CONTROL = re.compile(r"(查询天气|天气预报|天气怎么样|播放音乐|播放歌曲|(?:帮我|请|给我)?写(?:一[篇首段个])?.{0,6}(?:诗|文章|程序|脚本))")
_DECLINE_ACTION = re.compile(
    r"(?:不要|别|请勿|无需|不用|不必|不需要|不想|禁止|不)(?:再|给我|帮我|替我|继续|自动|任何)*"
    r"(?:建(?:立|一?个)?任务|创建|新建|设置(?:任务|监控|提醒|告警)|开启(?:检测|任务|告警)|监控|监测|报警|告警|通知|提醒)|"
    r"(?:取消|停止|暂停|关闭|删除)(?:当前|这[个位项]|该|原来的|所有|全部|已[有建]|的)*"
    r"(?:检测任务|监控任务|任务|提醒|告警|报警|通知)|"
    r"^(?:请)?(?:不要|别|不需要|不用)(?:在|当|因为)[^，,。；;！？!?]{1,38}(?:提醒我|通知我|报警)"
)
_PAST = re.compile(r"刚才|刚刚|昨天|昨晚|前天|上周|上星期|上个月|过去|之前|以前|历史|昨[日夜]|早些时候")
_LOOKUP = re.compile(r"查|检索|搜索|找找|找出|回放|回看|看看|看一下|有没有|是否|有无|出现过|来过|[吗？?]")
_RECORDED = re.compile(r"(?:回放|回看)(?:一下|下|当时|这段|该段)?(?:摄像头)?(?:录像|视频|记录)|"
                       r"(?:查找|查询|搜索|看一下|找出).{0,12}(?:录像记录|事件记录|告警记录)")


def capability_reason(instruction):
    """State the missing tool capability. Call only after obtaining the model's decision."""
    if _DECLINE_ACTION.search(instruction):
        return "指令要求不创建、关闭或取消提醒，未建立检测任务。"
    if _RECORDED.search(instruction) or (_PAST.search(instruction) and _LOOKUP.search(instruction)):
        return "这是对已有记录的查询，请使用事件搜索；未建立持续检测任务。"
    if _CONTROL.search(instruction):
        return "当前工具只根据摄像头中的可见画面触发提醒。"
    if _TIME.search(instruction):
        return "当前画面检测无法执行定时提醒或判断指定的持续时长。"
    if _DIRECTION.search(instruction):
        return "当前画面检测无法核实进出方向、跨线或交付结果。"
    return None


# Remove speech directed at the device rather than adding scene or object names.
_ALERT_END = re.compile(r"[，, ]*(?:的时候|的时候就|时就|时|就|请)?(?:提醒我|通知我|告诉我|报警|发出提醒)[。.!！ ]*$")
_TRIGGER_START = re.compile(r"^(?:(?:请)?(?:帮我看一下|帮我看看|帮我监测|帮我检测|监测|检测)|如果|一旦|当|观察到|看见|看到)+")
_NEGATED = re.compile(r"没有|未见|未出现|不(?:背|穿|戴|提|拿|在|开|关|坐|站|骑)|没(?:有|戴|穿|背)|^无(?!人空|人街)")
_POSITIVE_CONTROLS = re.compile(r"^(?:有人|请)?(?:提醒|通知|告诉)我(?:注意|看到)?")


def trigger_text(text):
    """Remove an alert's trailing speech act. Keep all constraints on its trigger."""
    stripped = _ALERT_END.sub("", text.strip())
    if stripped != text.strip():
        stripped = _TRIGGER_START.sub("", stripped)
    return stripped.strip(" ，,。") or text


def caption_text(answer, positive=False):
    text = unicodedata.normalize("NFKC", answer).strip().strip("*")
    # The small model sometimes echoes its formatting instruction after a completed caption.
    text = re.sub(r"[。.]\s*(?:只写反义句|只写短语|不解释)[。.]?$", "", text)
    quoted = re.fullmatch(r'.{0,48}叫做?[“"]([^“”"\n]+)[”"][。.]?', text)
    if quoted:
        text = quoted[1]
    text = text.strip('“”"。.')
    if positive:
        # Drop a trailing formatting acknowledgement, retaining the complete preceding caption.
        text = re.sub(r"[,，](?=[^,，]{0,28}(?:已保留|已原样抄写)$)[^,，]+$", "", text)
        text = _POSITIVE_CONTROLS.sub("", trigger_text(text)).strip()
        # Generic passing has no line/direction argument. The visible subject still applies.
        if len(text) > 4 and text.endswith("经过"):
            text = text[:-2]
    if any(word in text for word in ("提醒我", "通知我", "只写", "只答", "反义句", "无法回答", "什么意思")):
        raise ValueError("模型没有给出独立的画面描述")
    return _caption(text)[0]


def negation_based(text):
    return bool(_NEGATED.search(text))


def validate_model_contrast(positive, negative):
    """Do not treat dropping a qualifier from the target as evidence against it."""
    plan = validate_plan({"version": 1, "condition": positive, "negative_condition": negative})
    if negation_based(positive) or negation_based(negative):
        return plan
    def comparison_text(text):
        text = re.sub(r"([里的在是着])\1+", r"\1", text)
        return re.sub(r"的|子(?=[的人]|$)", "", text)
    target = comparison_text(plan["condition"])
    other = comparison_text(plan["negative_condition"])
    if len(other) >= 3 and len(other) <= len(target):
        parts = iter(target)
        if all(char in parts for char in other):
            raise ValueError("模型反例只重复或省略了目标特征，不能作为独立对照")
    return plan


def tool_choice(answer):
    choice = answer.strip().strip('“”"。.！! ')
    if choice in {"摄像头", "相机", "摄像机", "监控摄像头"}:
        return CREATE_TOOL
    if choice in {"闹钟", "天气预报", "聊天", "其他", "不执行"}:
        return NO_ACTION
    raise ValueError("模型没有明确选定摄像头或其他工具")
