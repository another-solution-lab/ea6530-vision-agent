"""Structured Chinese commercial query parser for the 5 core surveillance scenarios.

Parses natural language into:
- route: 'category_event' | 'person_query' | 'item_presence' | 'open_clip'
- category: motor_vehicle | car_bus_truck | non_motor_vehicle | bicycle | cat | dog | pet
- person_attrs: dict of strictly separated upper_color, lower_color, hat, glasses, gender, age
- carry_items: list of canonical items required to be carried/used by THAT SAME person
- present_items: list of canonical items for standalone item-presence queries
- open_terms: residual open-vocabulary text for hybrid vector reranking
"""
from dataclasses import dataclass, field
import re


# Canonical color normalization map (longest tokens matched first)
COLOR_SYNONYMS = {
    "black": ("黑色", "黑衣", "黑裤", "黑裙", "深黑", "纯黑", "黑"),
    "white": ("白色", "白衣", "白裤", "白裙", "米白", "纯白", "乳白", "雪白", "白"),
    "gray": ("灰色", "深灰", "浅灰", "银灰", "灰白", "灰"),
    "red": ("红色", "红衣", "红裤", "深红", "大红", "酒红", "紫红", "红"),
    "blue": ("蓝色", "蓝衣", "蓝裤", "深蓝", "浅蓝", "藏青", "藏蓝", "天蓝", "牛仔蓝", "蓝"),
    "green": ("绿色", "绿衣", "绿裤", "深绿", "浅绿", "军绿", "墨绿", "绿"),
    "yellow": ("黄色", "黄衣", "黄裤", "浅黄", "金黄", "明黄", "黄"),
    "orange": ("橙色", "橘色", "桔色", "橙黄", "橘黄", "橙", "橘", "桔"),
    "brown": ("棕色", "褐色", "咖啡色", "卡其色", "卡其", "驼色", "茶色", "棕", "褐", "咖"),
    "pink": ("粉红色", "粉色", "桃红", "玫红", "粉"),
    "purple": ("紫色", "深紫", "浅紫", "紫"),
}

COLOR_TOKEN_TO_CANON = {
    tok: canon for canon, toks in COLOR_SYNONYMS.items() for tok in toks
}
_COLOR_PATTERN = "|".join(
    re.escape(t) for t in sorted(COLOR_TOKEN_TO_CANON, key=len, reverse=True)
)

# Synonym groups used for soft visual matching (e.g., orange/yellow or gray/white boundary)
COLOR_COMPATIBLE = {
    "black": {"black": 1.0},
    "white": {"white": 1.0},
    "gray": {"gray": 1.0, "white": 0.25, "black": 0.25},
    "red": {"red": 1.0, "orange": 0.35, "pink": 0.30},
    "blue": {"blue": 1.0},
    "green": {"green": 1.0},
    "yellow": {"yellow": 1.0, "orange": 0.40},
    "orange": {"orange": 1.0, "yellow": 0.40, "red": 0.35},
    "brown": {"brown": 1.0, "orange": 0.20, "gray": 0.20},
    "pink": {"pink": 1.0, "red": 0.30, "purple": 0.25},
    "purple": {"purple": 1.0, "pink": 0.25, "blue": 0.20},
}

_UPPER_NOUNS = r"(?:上衣|上装|外套|夹克|羽绒服|卫衣|连帽衫|衬衫|衬衣|T恤|t恤|短袖|长袖|毛衣|风衣|大衣|马甲|背心|西装|衣服|衣物|衣)"
_LOWER_NOUNS = r"(?:裤子|长裤|短裤|牛仔裤|运动裤|休闲裤|西裤|裙子|长裙|短裙|半身裙|下装|下身衣物|下身|裤|裙)"

_RE_LOWER_COLOR = re.compile(
    rf"(?:下身|下装)?(?:穿|穿着|身穿|配|搭配|搭)?(?:一件|一条)?(?P<color>{_COLOR_PATTERN})色?的?(?:长款|短款|休闲|运动|牛仔)?(?P<noun>{_LOWER_NOUNS})"
)
_RE_UPPER_COLOR = re.compile(
    rf"(?:上身|上半身)?(?:穿|穿着|身穿|身着)?(?:一件)?(?P<color>{_COLOR_PATTERN})色?的?(?:长袖|短袖|长款|短款|连帽|休闲|运动|格子|条纹)?(?P<noun>{_UPPER_NOUNS})"
)

_RE_HAT_NEG = re.compile(r"(?:没戴|未戴|不戴|没有戴|无)帽子?")
_RE_HAT_POS = re.compile(r"(?:戴着?|头戴|佩戴)?(?:一顶|一个)?(?:帽子|鸭舌帽|棒球帽|渔夫帽|太阳帽|遮阳帽|草帽|安全帽|头盔|毛线帽|针织帽)|戴帽")

_RE_GLASSES_NEG = re.compile(r"(?:没戴|未戴|不戴|没有戴|无)(?:眼镜|墨镜)")
_RE_GLASSES_POS = re.compile(r"(?:戴着?|佩戴|架着)?(?:一副)?(?:眼镜|墨镜|太阳镜|近视镜|老花镜)")

_RE_MALE = re.compile(r"男性|男子|男人|男生|男孩|男童|小伙子?|先生|大叔|大爷|老头|爷爷|男")
_RE_FEMALE = re.compile(r"女性|女子|女人|女生|女孩|女童|姑娘|女士|小姐|阿姨|老太太|奶奶|女")

_RE_AGE_ELDERLY = re.compile(r"老年人|老人|长辈|年长|老头|老太太|大爷|爷爷|奶奶|老者")
_RE_AGE_CHILD = re.compile(r"儿童|小孩|孩子|小朋友|男童|女童|男孩|女孩|幼童|宝宝")
_RE_AGE_YOUNG = re.compile(r"青年|年轻人|年轻|小伙子?|姑娘|女生|男生|学生")
_RE_AGE_MIDDLE = re.compile(r"中年人?|大叔|阿姨")

# Person & carrying hints
_RE_PERSON_HINT = re.compile(r"人|人员|行人|男性|女性|男子|女子|男人|女人|老人|青年|中年|儿童|小孩|男孩|女孩|女生|男生|顾客|员工")
_RE_CARRY_VERB = re.compile(r"背着?|身背|挎着?|斜挎|肩背|提着?|拎着?|拿着?|手持|手拿|手提|手拎|举着?|打着?|撑着?|抱着?|携带|带着?|使用|用着?|玩着?|看着?|打电话")

# Category event patterns (Scenarios 2, 3, 4)
_RE_NON_MOTOR = re.compile(r"非机动车|电动自行车|电瓶车|两轮电动车|电动车|电动踏板|电摩")
_RE_BICYCLE = re.compile(r"自行车|单车|脚踏车|骑车|骑行")
_RE_MOTOR_GENERIC = re.compile(r"机动车|机动车辆|车辆")
_RE_CAR_BUS_TRUCK = re.compile(r"汽车|小汽车|轿车|小轿车|私家车|货车|卡车|公交车|公共汽车|大巴车?|客车|面包车|越野车|SUV|suv|皮卡")
_RE_MOTORCYCLE = re.compile(r"摩托车|燃油摩托|机车")
_RE_CAT = re.compile(r"猫咪|小猫|宠物猫|猫")
_RE_DOG = re.compile(r"小狗|宠物狗|狗狗|狗|犬")
_RE_PET = re.compile(r"宠物")

# Item patterns (Scenario 5)
_RE_BACKPACK = re.compile(r"双肩背?包|书包")
_RE_HANDBAG = re.compile(r"手提包|手拎包|提包|拎包|斜挎包|单肩包|挎包|手包")
_RE_BAG_GENERIC = re.compile(r"背包|包袋|包包|包")
_RE_UMBRELLA = re.compile(r"雨伞|遮阳伞|阳伞|太阳伞|撑伞|打伞|拿伞|伞")
_RE_PHONE = re.compile(r"智能手机|手机|打电话|电话")
_RE_LAPTOP = re.compile(r"笔记本电脑|手提电脑|便携电脑|笔记本|电脑")


@dataclass
class ParsedQuery:
    raw: str
    route: str  # 'category_event' | 'person_query' | 'item_presence' | 'open_clip'
    category: str = ""  # motor_vehicle | car_bus_truck | non_motor_vehicle | bicycle | cat | dog | pet
    person_attrs: dict = field(default_factory=dict)  # upper, lower, hat, glasses, gender, age
    carry_items: list = field(default_factory=list)   # list of item groups, e.g. [["backpack", "handbag"]]
    present_items: list = field(default_factory=list)  # for item_presence
    open_terms: str = ""

    def to_dict(self):
        return {
            "raw": self.raw,
            "route": self.route,
            "category": self.category,
            "person_attrs": dict(self.person_attrs),
            "carry_items": [list(g) for g in self.carry_items],
            "present_items": list(self.present_items),
            "open_terms": self.open_terms,
        }


def parse_query(text: str) -> ParsedQuery:
    raw = str(text or "").strip()
    clean = re.sub(r"\s+", "", raw.strip("。！？!?,.，、 "))
    if not clean:
        return ParsedQuery(raw=raw, route="open_clip")

    # 1. Extract person attributes first (strictly separating lower vs upper!)
    attrs = {}
    work = clean

    # Lower clothing color FIRST so "白色上衣和黑色裤子" never bleeds into upper
    m_low = _RE_LOWER_COLOR.search(work)
    if m_low:
        attrs["lower"] = COLOR_TOKEN_TO_CANON[m_low.group("color")]
        work = work[:m_low.start()] + " " + work[m_low.end():]

    m_up = _RE_UPPER_COLOR.search(work)
    if m_up:
        attrs["upper"] = COLOR_TOKEN_TO_CANON[m_up.group("color")]
        work = work[:m_up.start()] + " " + work[m_up.end():]

    if _RE_HAT_NEG.search(clean):
        attrs["hat"] = False
    elif _RE_HAT_POS.search(clean):
        attrs["hat"] = True

    if _RE_GLASSES_NEG.search(clean):
        attrs["glasses"] = False
    elif _RE_GLASSES_POS.search(clean):
        attrs["glasses"] = True

    # Age before gender so "男孩"/"女孩" can set both age & gender cleanly
    if _RE_AGE_ELDERLY.search(clean):
        attrs["age"] = "elderly"
    elif _RE_AGE_CHILD.search(clean):
        attrs["age"] = "child"
    elif _RE_AGE_YOUNG.search(clean):
        attrs["age"] = "young"
    elif _RE_AGE_MIDDLE.search(clean):
        attrs["age"] = "middle"

    if _RE_MALE.search(clean) and not _RE_FEMALE.search(clean):
        attrs["gender"] = "male"
    elif _RE_FEMALE.search(clean) and not _RE_MALE.search(clean):
        attrs["gender"] = "female"

    # 2. Extract Scenario 5 items (distinguish person-carrying vs item-presence!)
    item_groups = []
    # Check specific bag types vs generic bag (avoid matching "笔记本" or "面包车")
    if _RE_BACKPACK.search(clean):
        item_groups.append(["backpack"])
    elif _RE_HANDBAG.search(clean):
        item_groups.append(["handbag"])
    elif _RE_BAG_GENERIC.search(clean) and "面包" not in clean and "包装" not in clean:
        item_groups.append(["backpack", "handbag"])

    if _RE_UMBRELLA.search(clean):
        item_groups.append(["umbrella"])
    if _RE_PHONE.search(clean):
        item_groups.append(["phone"])
    if _RE_LAPTOP.search(clean):
        item_groups.append(["laptop"])

    has_person_intent = bool(attrs or _RE_PERSON_HINT.search(clean) or _RE_CARRY_VERB.search(clean))
    # Explicit "画面中有/出现/有...的画面" without person/carrying verb -> item_presence!
    carry_explicit = bool(_RE_CARRY_VERB.search(clean) or _RE_PERSON_HINT.search(clean) or "打伞" in clean or "撑伞" in clean or "拿伞" in clean or "背包" in clean)

    if item_groups:
        if attrs or carry_explicit:
            return ParsedQuery(
                raw=raw,
                route="person_query",
                person_attrs=attrs,
                carry_items=item_groups,
                open_terms=raw,
            )
        flat = sorted({it for grp in item_groups for it in grp})
        return ParsedQuery(
            raw=raw,
            route="item_presence",
            present_items=flat,
            open_terms=raw,
        )

    # 3. Check Category Events (Scenarios 2, 3, 4) — check Non-Motor BEFORE Motor because "非机动车" contains "机动车"!
    if not attrs:
        if _RE_NON_MOTOR.search(clean):
            return ParsedQuery(raw=raw, route="category_event", category="non_motor_vehicle", open_terms=raw)
        if _RE_BICYCLE.search(clean):
            return ParsedQuery(raw=raw, route="category_event", category="bicycle", open_terms=raw)
        if _RE_CAR_BUS_TRUCK.search(clean) and not _RE_MOTOR_GENERIC.search(clean):
            return ParsedQuery(raw=raw, route="category_event", category="car_bus_truck", open_terms=raw)
        if _RE_MOTOR_GENERIC.search(clean) or _RE_MOTORCYCLE.search(clean):
            return ParsedQuery(raw=raw, route="category_event", category="motor_vehicle", open_terms=raw)
        if _RE_CAT.search(clean) and not _RE_DOG.search(clean):
            return ParsedQuery(raw=raw, route="category_event", category="cat", open_terms=raw)
        if _RE_DOG.search(clean) and not _RE_CAT.search(clean):
            return ParsedQuery(raw=raw, route="category_event", category="dog", open_terms=raw)
        if _RE_PET.search(clean):
            return ParsedQuery(raw=raw, route="category_event", category="pet", open_terms=raw)

    # 4. Person multi-attribute query (Scenario 1)
    if attrs:
        return ParsedQuery(
            raw=raw,
            route="person_query",
            person_attrs=attrs,
            carry_items=[],
            open_terms=raw,
        )

    # 5. Open-vocabulary fallback
    return ParsedQuery(raw=raw, route="open_clip", open_terms=raw)
