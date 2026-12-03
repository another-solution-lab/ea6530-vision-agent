"""Parse text queries for CPU candidate proposals."""

import re

COLORS = {
    "orange": ("橙", "橘", "桔"),
    "yellow": ("黄",),
    "blue": ("蓝",),
    "black": ("黑",),
    "gray": ("灰",),
    "white": ("白",),
    "red": ("红",),
    "green": ("绿",),
    "purple": ("紫",),
    "pink": ("粉红", "粉"),
    "brown": ("棕", "褐", "咖啡", "咖"),
}
COLOR_TOKENS = {token: key for key, tokens in COLORS.items() for token in tokens}
BAGS = {"sling": ("斜挎", "斜跨", "斜背", "交叉背"), "backpack": ("双肩", "双背带")}


def target_fields(target):
    parts = target.split("_")
    color = next((p for p in parts if p in COLORS), None)
    bag = next((p for p in parts if p in BAGS), None)
    return color, bag


PREFIX = (
    r"(?:(?:请)?(?:帮我|替我|帮忙)?(?:查找|查询|搜索|找出|找一找|找一下|找找|找|看看)(?:一下)?)?"
    r"(?:画面中|画面里|视频中|视频里)?(?:有没有|是否有|有)?(?:一个|一位)?"
)
COLOR_TERMS = "|".join(
    re.escape(w) for w in sorted(COLOR_TOKENS, key=len, reverse=True)
)
OBSERVED_COLOR = re.compile(COLOR_TERMS)
CLOTHING = rf"(?:(?:身穿|穿着?|穿了)(?:一件)?)?(?P<color>{COLOR_TERMS})(?:色)?(?:的)?(?:上衣|衣服|上装|衣)"
BAG = r"(?:身上)?(?:身背|背着?|挎着?|斜挎着?)(?:了)?(?:一个|一只)?(?P<bag>双肩(?:背)?包|单肩斜[挎跨]包|斜[挎跨]包)"
# Optional groups enable color only, bag only, or color and bag on the same person.
PERSON_QUERY = re.compile(
    PREFIX
    + r"(?:"
    + CLOTHING
    + r")?(?:(?:，|,|、)?(?:并且|同时|而且|并|且|还)?"
    + BAG
    + r")?(?:的)?(?:人员|人)?"
)

# Future-dependent conditions (arrival, putting it down, leaving), a second
# person or an extra object do not fit this single-frame hand predicate.
HELD_QUERY = re.compile(
    PREFIX
    + r"(?:(?:同一个|一个|一位)?(?:人员|人))?(?:正在|正)?"
    + r"(?:(?:用)?双手|手里|手中|手上|怀里|怀中|手)?"
    + r"(?:拿着或怀里抱着|拿着?|抱着?|搬着?|捧着?|提着?|举着?|持有|持)"
    + r"(?:一[只个箱])?(?:快递纸箱|包装纸箱|包装纸盒|纸板箱|包装箱|包装盒|纸箱|纸盒|箱子|箱状包裹)"
    + r"(?:的)?(?:人员|人)?"
)


def holding_query(query):
    text = re.sub(r"\s+", "", str(query).strip("。.!！?？ "))
    return HELD_QUERY.fullmatch(text) is not None


def predicate(query):
    text = re.sub(r"\s+", "", str(query).strip("。.!！?？ "))
    text = re.sub(
        r"(?:橙黄|橘黄|桔黄|黄橙)(?=色?(?:的)?(?:上衣|衣服|上装|衣))", "黄", text
    )
    found = PERSON_QUERY.fullmatch(text)
    if not found:
        return None
    color = COLOR_TOKENS.get(found["color"])
    bag = (
        ("backpack" if found["bag"].startswith("双肩") else "sling")
        if found["bag"]
        else None
    )
    return "_".join(p for p in (color, bag) if p) or None
