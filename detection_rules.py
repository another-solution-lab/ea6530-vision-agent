"""Typed, inspectable predicates for the finite set of live executors, independent of wording."""
import math
import re

from structured_engine.query_parser import parse_query

RULE_SCHEMA = "visual_rule_v3"
KINDS = {"person_presence", "person_dwell", "delivery_arrival", "vehicle_entry", "vehicle_dwell",
         "pet_entry", "object_left", "object_removed"}
ITEMS = {"parcel", "backpack", "handbag", "umbrella", "phone", "laptop", "suitcase"}
TARGETS = {"person", "motor_vehicle", "non_motor_vehicle", "bicycle", "cat", "dog", *ITEMS}
FIELDS = {"version", "kind", "condition", "negative_condition", "targets", "zone", "duration_seconds",
          "cooldown_seconds", "min_observations", "attributes", "carry_items", "require_transition"}
FULL_FRAME = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
ATTRIBUTES = {
    "upper": {"black", "white", "gray", "red", "blue", "green", "yellow", "orange", "brown", "pink", "purple"},
    "lower": {"black", "white", "gray", "red", "blue", "green", "yellow", "orange", "brown", "pink", "purple"},
    "hat": {True, False}, "glasses": {True, False},
    "gender": {"male", "female"}, "age": {"child", "young", "middle", "elderly"},
}


def validate_rule(plan):
    if not isinstance(plan, dict) or set(plan) != FIELDS or type(plan["version"]) is not int or plan["version"] != 2:
        raise ValueError("检测规则格式无效")
    if plan["kind"] not in KINDS:
        raise ValueError("当前执行器不支持这类检测")
    for key in ("condition", "negative_condition"):
        if not isinstance(plan[key], str) or not 1 <= len(plan[key]) <= 300 or any(not c.isprintable() for c in plan[key]):
            raise ValueError("请使用简短、单行的检测条件")
    targets = plan["targets"]
    if not isinstance(targets, list) or not targets or len(targets) > 5 or any(not isinstance(t,str) or t not in TARGETS for t in targets):
        raise ValueError("检测对象无效")
    for key, maximum in (("duration_seconds", 86400), ("cooldown_seconds", 3600)):
        v = plan[key]
        if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= maximum:
            raise ValueError("持续时间或提醒间隔无效")
    if type(plan["min_observations"]) is not int or not 2 <= plan["min_observations"] <= 10:
        raise ValueError("需要至少两次独立观察")
    if type(plan["require_transition"]) is not bool:
        raise ValueError("状态变化参数无效")
    zone = plan["zone"]
    if not isinstance(zone, list) or not 3 <= len(zone) <= 12:
        raise ValueError("请圈选有效提醒区域")
    for point in zone:
        if not isinstance(point, list) or len(point) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in point):
            raise ValueError("提醒区域超出画面")
    area = abs(sum(zone[i][0]*zone[(i+1)%len(zone)][1]-zone[(i+1)%len(zone)][0]*zone[i][1] for i in range(len(zone))))/2
    if area < .0001:
        raise ValueError("提醒区域过小")
    attrs = plan["attributes"]
    if not isinstance(attrs, dict) or any(k not in ATTRIBUTES or type(v) not in (str,bool) or v not in ATTRIBUTES[k] for k,v in attrs.items()):
        raise ValueError("人物属性条件无效")
    if any(k in attrs and type(attrs[k]) is not bool for k in ("hat", "glasses")):
        raise ValueError("帽子与眼镜条件必须明确")
    groups = plan["carry_items"]
    if not isinstance(groups, list) or len(groups) > 4 or any(not isinstance(g,list) or not g or len(g)>5 or any(not isinstance(it,str) or it not in ITEMS for it in g) for g in groups):
        raise ValueError("携带物条件无效")
    if plan["kind"] == "delivery_arrival" and (targets != ["person"] or groups != [["parcel"]]):
        raise ValueError("快递到访需要同一人物的包裹证据")
    if plan["kind"] in ("person_presence", "person_dwell") and targets != ["person"]:
        raise ValueError("人物规则的对象不一致")
    if plan["kind"] == "pet_entry" and any(t not in ("cat","dog") for t in targets):
        raise ValueError("宠物规则的对象不一致")
    if plan["kind"] in ("vehicle_entry","vehicle_dwell") and any(t not in ("motor_vehicle","non_motor_vehicle","bicycle") for t in targets):
        raise ValueError("车辆规则的对象不一致")
    if plan['kind'] not in ('person_presence','person_dwell','delivery_arrival') and (attrs or groups):
        raise ValueError('当前人物属性与携带条件只能用于人物任务')
    if plan["kind"] in ("object_left","object_removed") and (any(t not in ITEMS for t in targets) or attrs or groups):
        raise ValueError("物品状态规则不能包含未实现的人物条件")
    # Return an independent JSON-compatible plan; callers may keep their own draft.
    return {**plan, "targets":list(targets), "zone":[list(p) for p in zone],
            "attributes":dict(attrs), "carry_items":[list(g) for g in groups]}


def seconds_in(text):
    match = re.search(r"(\d+(?:\.\d+)?)\s*(秒|分钟|小时)", text)
    if match:
        return float(match[1]) * {"秒":1, "分钟":60, "小时":3600}[match[2]]
    if '半分钟' in text:return 30
    match=re.search(r'([一二两三四五六七八九十百]+)\s*(秒|分钟|小时)',text)
    if match:
        digits={'一':1,'二':2,'两':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
        total=0;current=0
        for char in match[1]:
            if char in digits:current=digits[char]
            else:total+=(current or 1)*{'十':10,'百':100}[char];current=0
        return (total+current)*{'秒':1,'分钟':60,'小时':3600}[match[2]]
    return None


def compile_rule(text, *, zone=None, cooldown_seconds=30):
    """Compile supported observable intent; never silently convert an unknown action to presence.

    This is an application compiler, not claimed as a model answer. Natural-language
    tool routing and the raw model response are recorded separately by the Agent.
    """
    text = str(text).strip()
    if not text or re.search(r"不要|不需要|不用提醒|取消|暂停|删除|昨天|历史|签收|送达成功|左转|右转|从左|从右|跨线|越线", text):
        return None
    if re.search(r'没有人|没人|无人|没有车|没有猫|没有狗|人数|数量|\d+\s*个?人|[一二两三四五六七八九十]个人',text):return None
    if re.search(r'(?:黑|白|灰|红|蓝|绿|黄|橙|棕|粉|紫)(?:色的?|的)?(?:背包|包|帽|眼镜|雨伞|伞|手机|电脑|汽车|车)',text):return None
    if re.search(r'或|或者',text) and not re.search(r'猫或狗|狗或猫|纸箱或快递袋|快递袋或纸箱',text):return None
    if re.search(r'离开|出门|走出|驶出|逆行|向左|向右|定时|闹钟|明天|每隔|每天|晚上|上午|下午|点钟|\d+[:：]\d+',text):return None
    if re.search(r"跑步|打架|摔倒|抽烟|打电话|开门|关门|人脸|陌生人|熟人|偷窃|付款|计数|骑|驾驶|遛|安全帽|制服", text):
        return None
    parsed = parse_query(text)
    attrs = dict(parsed.person_attrs)
    carry = [list(g) for g in parsed.carry_items]
    seconds = seconds_in(text)
    if seconds is not None and seconds <= 0:return None
    if seconds is None and re.search(r'秒|分钟|小时',text):return None
    duration = seconds or 0
    transition = bool(re.search(r"进入|进来|到访|闯入|到达|靠近", text))
    targets = []
    item_words = (("parcel",r"快递|包裹|纸箱|箱子"), ("umbrella",r"伞"), ("phone",r"手机"),
                  ("laptop",r"笔记本|电脑"), ("backpack",r"背包|双肩包|书包"),
                  ("handbag",r"手提包|包"), ("suitcase",r"行李箱"))
    item = next((name for name, pattern in item_words if re.search(pattern,text)), None)
    if item and re.search(r"拿走|取走|移走|被拿|被取|不见|消失",text):
        kind, targets, carry, duration, transition = "object_removed", [item], [], seconds or 3, True
    elif item and re.search(r"留下|放下|遗留|遗落|留在",text):
        kind, targets, carry, duration, transition = "object_left", [item], [], seconds or 10, True
    elif item == "parcel" and re.search(r"人|送|派|到|来",text):
        kind, targets, carry, duration = "delivery_arrival", ["person"], [["parcel"]], 1
    elif re.search(r"猫|狗|宠物",text):
        kind = "pet_entry"
        targets = [v for v,word in (("cat","猫"),("dog","狗")) if word in text] or ["cat","dog"]
    elif re.search(r"机动车|汽车|车辆|自行车|电动车|摩托|单车",text):
        targets = ["non_motor_vehicle" if re.search(r"非机动车|电动车|电动自行车",text) else
                   "bicycle" if re.search(r"自行车|单车",text) else "motor_vehicle"]
        kind = "vehicle_dwell" if re.search(r"停留|停放|占位|停车|驻留",text) else "vehicle_entry"
        if kind == "vehicle_dwell":duration = seconds or 30
    elif re.search(r"人|人员",text):
        if re.search(r"拿|抱|携带|手持|背着|拎|提着",text) and not carry:
            return None
        # Duration is an observable dwell only when the request says so.
        kind = "person_dwell" if re.search(r"停留|驻留|滞留|徘徊|持续出现",text) else "person_presence"
        targets = ["person"]
        if kind == "person_dwell":duration = seconds or 30
        elif seconds is not None:return None
    else:
        return None
    if seconds is not None and kind in ("pet_entry","vehicle_entry","delivery_arrival"):
        return None
    return validate_rule(dict(version=2, kind=kind, condition=text,
                              negative_condition="未满足本任务的目标、区域与时间条件", targets=targets,
                              zone=zone if zone is not None else [list(p) for p in FULL_FRAME],
                              duration_seconds=duration, cooldown_seconds=cooldown_seconds,
                              min_observations=2, attributes=attrs, carry_items=carry,
                              require_transition=transition))
