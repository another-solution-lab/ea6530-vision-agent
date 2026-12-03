"""Evidence-based, single-call candidate filtering on an already admitted InternVL runner."""
from dataclasses import dataclass
import hashlib
import io
import re
from PIL import Image, ImageOps

from review_proposals import WORN_BAG
from vlm_runtime.attributes import CLOTHING, COLORS, COLOR_TOKENS, PREFIX, holding_query, predicate, target_fields
from vlm_runtime.contract import plain


class SearchMatchError(RuntimeError):
    """No inference result was obtained. The candidate remains unchecked."""


class _Unparsed(ValueError):
    """A completed inference supplied no reliably decodable evidence."""


# Keep the historical wording for the validated color / carry / hand observations.
OBSERVE = "列出画面中每个人，每人一行写：上衣=颜色；背包=背法和样式；手中=物件。未见写无，看不清写不清。不要解释。"
WORN = "逐人按实际可见内容写：包体=物品颜色和所在身体位置；包带=可见带子从哪里到哪里；手中=物件。未见写无，不清写不清，无人写无人。"
IMAGE = "忽略背景。分两行，以“上图：”“下图：”开头，各写主体及显眼的衣色、携带物或外观。最后一行“等级：”只填一个数字：主要特征相似2，部分相似1，不同或不清0。"
GENERIC = "条件：{}。只写：依据=这张画面里与条件有关的具体可见细节；等级=2均明确、1可见部分符合、0矛盾或不清。"
DEEP = "图中有“{}”吗？{}A是；B否；C看不清。只答字母。"
UNKNOWN = re.compile(r"看不[清出见到]|不[清明]|未知|无法|难以|不确定|模糊|遮挡|疑似|可能|好像|似乎|或许|看起来像|类似|好似")
ABSENT = re.compile(r"^无(?:[。\s]|$)|没(?:有|看见|见|背|拿)|未见|未背|不背|空手|不是|并非|而非")
NEGATED = re.compile(r"没有|未见|不是|并非|不带|没拿|不拿|空手|而非")
HELD_BAG = re.compile(r"手(?:提|拎|拿|持)|单手提|提袋|拎在手|提在手|手里|手中")
BAG_OBJECT = re.compile(r"背包|书包|包体|挎包|肩包|包袋|[个只色的]包(?:$|[在位挂靠背，、,])|包(?:位于|在)")
BODY_POS = re.compile(r"后背|背部|背上|背后|身后|肩后|身侧|身体侧|侧身|一侧|腰[旁侧间部]|胯[旁侧部]|髋[旁侧部]|腋下|胸前|腹前|臀侧")
SHOULDER = re.compile(r"[左右双两]肩|肩[上膀部头侧后]")
GARMENT = re.compile(r"衣[物服]|上衣|外衣|外套|夹克|羽绒服|背心|马甲|卫衣|衬衫|裤子|裙子|袖子")
STRAP_ROUTE = re.compile(
    r"(?:[左右双两]?肩(?:膀|部|上)?|后背|背部|胸前|腰侧)[^，,。；;\n]{0,10}?"
    r"(?:到|至|通往|通向)(?:了)?(?:人物的?|身体的?|[他她]的)?"
    r"(?:[左右另对]?[侧边]?(?:肩|腰|胯|髋|腋下)|背部|后背|胸前|包(?:的)?(?:顶|底|上|下|侧|身|体))"
)
STRAP_POS = re.compile(r"肩(?:膀|头|部|上|至|到|连接|垂|下来)|左肩|右肩|双肩|两肩|绕肩|搭肩|过肩|跨肩|斜过|斜跨|斜挎|横过胸|跨过胸")
CROSS = re.compile(r"斜[挎跨背]|斜[着向]?过|横跨胸|交叉背|从[左右]肩.{0,8}(?:对侧|[腰胯髋])")
TWO_STRAPS = re.compile(r"双肩(?:包|背|带)|两(?:条|根)?肩带|双背带|两肩")
PACKAGE = re.compile(r"纸(?:质|板)?(?:包装)?[箱盒]|瓦楞[纸板]*[箱盒]|(?:包装|快递|邮寄|礼品|礼物|水果|食品|零食|蛋糕|糕点|饼干|茶叶|披萨|牛奶|鞋)[箱盒]|礼盒")
NOT_HELD_PACKAGE = re.compile(r"旁边|身旁|地[上面]|桌[上面]|脚[边下]|放[置在]|靠近|手边|手旁|[箱盒]状|形似|机顶盒|电器盒|工具箱|行李箱")
FIELD = re.compile(r"(上衣|背包|手中|包体|包带|依据|证据|参考图|候选图|上图|下图|等级)\s*[=：:]")
PERSON = re.compile(r"第[一二三四五六七八九十\d]+[个位名]?人|人物\s*[\d一二三四五六七八九十]+|另一个人|另一人|前者|后者")
NO_PEOPLE = re.compile(r"(?:图中|图像中|画面中|画面里)?(?:无人|没人|没有人[物员]?|未见人[物员]?)[。.!！ ]*")
WORD_COLORS = re.compile("|".join(re.escape(v) for v in sorted(
    {word for words in COLORS.values() for word in words}, key=len, reverse=True)))
COLOR_ID = {word:key for key,words in COLORS.items() for word in words}
BODY_DETAIL = re.compile(WORD_COLORS.pattern + r"|米色|卡其|藏青|驼色|银色|金色|深色|浅色|长方|方形|圆形|拉链|侧袋")
COLOR_WORN = re.compile(PREFIX + CLOTHING + r"(?:并且|同时|还|并|且)?(?:身上)?(?:身背|背着?)(?:一[只个])?(?:背包|包)(?:的)?(?:人|人员|行人)?")
SHORT_CARRY = re.compile(PREFIX + r"(?P<color>" + WORD_COLORS.pattern + r")色?衣(?:且|并)?(?:背着?)?(?P<bag>斜挎|双肩)(?:背?包)?的?(?:人|人员|行人)?")


@dataclass(frozen=True)
class QueryContext:
    kind: str
    prompt: str
    color: str = ""
    bag: str = ""
    reference: object = None
    reference_digest: bytes = b""


def _display_image(data):
    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > 32_000_000:
            raise ValueError("图片尺寸过大")
        im.draft("RGB", (896, 896))
        return ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"), (448, 222), Image.Resampling.BICUBIC)


def prepare_query(text="", reference_bytes=None):
    if reference_bytes is not None:
        return QueryContext("image", IMAGE, reference=_display_image(reference_bytes),
                            reference_digest=hashlib.sha256(reference_bytes).digest())
    text = plain(text)
    if holding_query(text):
        return QueryContext("hands", OBSERVE)
    compact = re.sub(r"\s+", "", text.strip("。！？!.? "))
    short = SHORT_CARRY.fullmatch(compact)
    if short:
        return QueryContext("attributes", OBSERVE, COLOR_ID[short["color"]],
                            "sling" if short["bag"] == "斜挎" else "backpack")
    color_worn = COLOR_WORN.fullmatch(compact)
    if color_worn:
        return QueryContext("worn", WORN.replace("包体=","上衣=颜色；包体="),
                            COLOR_TOKENS[color_worn["color"]])
    if WORN_BAG.fullmatch(compact) and "书包" not in compact:
        return QueryContext("worn", WORN)
    target = predicate(text)
    if target:
        color, bag = target_fields(target)
        return QueryContext("attributes", OBSERVE, color or "", bag or "")
    return QueryContext("text", GENERIC.format(text))


def prepare_deep_query(text):
    """Compact opt-in visual entailment; keep verbose observation prompts for their existing callers."""
    from deep_query import compile_intent
    intent=compile_intent(text)
    return QueryContext('deep', DEEP.format(intent.visual,'同一目标须满足全部条件。'if intent.person else '须满足全部描述。'))


def _rows(answer, fields):
    """Keep separate people's records apart, including fields emitted on separate lines."""
    records, row = [], {}
    for line in PERSON.sub("\n人物1：",answer.replace("**","")).splitlines():
        matches = list(FIELD.finditer(line))
        if row and PERSON.search(line[:matches[0].start()] if matches else line):
            records.append(row)
            row = {}
        for i,m in enumerate(matches):
            key = {"参考图":"上图","候选图":"下图","证据":"依据"}.get(m[1],m[1])
            if key not in fields:
                continue
            if key in row:
                records.append(row)
                row = {}
            value = line[m.end():matches[i+1].start() if i+1<len(matches) else None].strip(" ；;，,。*\t")
            if value:
                row[key] = value
    if row:
        records.append(row)
    return records


def _visible(value):
    return bool(value and not UNKNOWN.search(value) and not ABSENT.search(value))


def _color_grade(value, color):
    if not _visible(value):
        return 0
    found = {COLOR_ID[v] for v in WORD_COLORS.findall(value)}
    if color in found:
        return 2 if found == {color} else 1
    return int(bool(found & {"orange", "yellow"}) and color in ("orange", "yellow"))


def _worn_grade(row):
    body, strap, hands = (row[k] for k in ("包体", "包带", "手中"))
    if not _visible(body) or HELD_BAG.search(body):
        return 0
    if not _visible(strap) or HELD_BAG.search(strap):
        return 0
    if _visible(hands) and re.search(r"包|袋", hands) and not re.search(r"另|同时|第二", hands):
        return 0
    # Under "bag body", the model often gives just color and position.
    # Require both a localized physical body and an independent strap route.
    if (not GARMENT.search(body) and BODY_DETAIL.search(body)
            and (BODY_POS.search(body) or SHOULDER.search(body))
            and STRAP_ROUTE.search(strap)):
        return 2 if SHOULDER.search(strap) else 1
    if not BAG_OBJECT.search(body):
        return 0
    if not STRAP_POS.search(strap):
        return 0
    if BODY_POS.search(body) and (WORD_COLORS.search(body) or re.search(r"方形|圆形|长方|拉链|侧袋", body)):
        return 2
    # A colored bag alone or the words 'backpack/on shoulder' alone are insufficient.
    return int(bool(BODY_POS.search(body) or WORD_COLORS.search(body)))


def _attribute_grade(row, ctx):
    parts = []
    if ctx.color:
        parts.append(_color_grade(row["上衣"], ctx.color))
    if ctx.bag:
        value = row["背包"]
        hand = row["手中"]
        style = CROSS if ctx.bag=="sling" else TWO_STRAPS
        if (not _visible(value) or HELD_BAG.search(value) or
                (_visible(hand) and re.search(r"背包|挎包|肩包", hand) and "另" not in hand)):
            return 0
        parts.append(2 if style.search(value) else 0)
    return min(parts,default=0)


# Associate colors with the relevant object. A shared wall, cabinet or floor
# should not turn two different people or carried items into a match.
_IMAGE_TONE = r"浅灰|深灰|浅蓝|深蓝|浅绿|深绿|卡其|藏青|浅色|深色|米白|米黄|米色|银色|金色|黑|白|灰|红|橙|橘|黄|蓝|绿|紫|粉|棕|褐"
_IMAGE_TOP = r"外套|夹克|上衣|羽绒服|卫衣|连帽衫|衬衫|短袖|长袖|衣服|大衣|背心|马甲|T恤"
_IMAGE_BAG = r"双肩背包|双肩包|单肩包|斜挎包|挎包|书包|背包"
_IMAGE_OBJECTS = (
    r"猫咪|小猫|猫",r"小狗|狗|犬",r"鸟|鹦鹉",r"小轿车|轿车|汽车|越野车",
    r"自行车|单车",r"摩托车|电动车",r"公交车|大巴",r"卡车|货车",r"纸盒|纸箱|包装盒|包装箱",
    r"杯子|水杯|马克杯",r"瓶子|水瓶",r"雨伞|阳伞",r"椅子|座椅",r"行李箱|拉杆箱",r"手机|电话",
)
_COLOR_FAMILIES = ({"黑","深色","深灰","藏青","深蓝"},{"白","米白","米色","浅灰","浅色","银色"},
                   {"橙","橘","黄","金色","米黄"},{"红","橙","橘"},{"棕","褐","卡其"},{"蓝","浅蓝","深蓝","藏青"},
                   {"绿","深绿","浅绿"},{"灰","浅灰","深灰"})
_IMAGE_BACKGROUND = re.compile(r"背景|镜头(?:拍摄|显示)|房间里有|站在一个|身后的(?:墙|门|书架)")
_IMAGE_NEG_BAG = re.compile(r"(?:没有|未见|未背|没背|无)(?:看见|看到|明显|任何|携带|背着|的){0,3}(?:背包|书包|挎包|肩包|包)")
_IMAGE_WORN = re.compile(r"(?:背着|身背|挎着|肩背|斜挎).{0,9}包|(?:包体|背包).{0,6}(?:肩上|背上|背部)")
_IMAGE_HELD = re.compile(r"(?:手(?:里|中|上)(?:拿着?|持|托着?|抱着?)?|拿着|抱着|捧着|托着|拎着|提着)[^，,。；;]{0,12}")
_IMAGE_HAND_BAG = re.compile(r"(?:手提|手拎|手持|手里拿着?|拎着|提着|拿着)[^，,。；;]{0,8}?(?:包|袋)")
_IMAGE_HEADER = re.compile(r"(?:\*\*)?(上图|下图|参考图|候选图|等级)(?:\*\*)?\s*[=：:]")
_GENERIC_IMAGE = re.compile(r"^(?:[上下]图|可见特征|主体|特征|物品|一个人|有人|人[物员]?|画面|相似|相同|一样|符合|具体可见特征|可以看到|明显|有|的|个|是|[，：:、;；\s])+$")


def _object_tone(text, noun):
    pattern = rf"({_IMAGE_TONE})(?:色|的|色的)?(?:长款|短款|连帽|休闲|运动|大型|大|小|拉链)?(?:{noun})"
    match = re.search(pattern,text)
    if match:
        return match[1]
    match = re.search(rf"(?:{noun})(?:的)?颜色(?:是|为|呈)?({_IMAGE_TONE})",text)
    return match[1] if match else ""


def _tone_agreement(a,b):
    if not a or not b:
        return 0
    if a==b:
        return 2
    return int(any(a in group and b in group for group in _COLOR_FAMILIES))


def _subject(text):
    # Some generations echo the other image *inside* this image's field.
    return _IMAGE_BACKGROUND.split(text,1)[0].strip(" 。；，,\n")


_IMAGE_SUBFIELD = re.compile(r"(主体|(?:显眼的)?衣色|携带物)\s*[：:=]")
_IMAGE_APPAREL_COLOR = re.compile(rf"({_IMAGE_TONE})(?:色)?(?:的)?(?:{_IMAGE_TOP})?")
_IMAGE_HUMAN = re.compile(r"人|男[子生士]|女[子生士]|学生|孩[子童]|顾客|行者|保安|快递员")


def _labelled_bag_side(text):
    """Read this image's own labels without combining people or using the bag name as its position."""
    fields = {}
    headings = list(_IMAGE_SUBFIELD.finditer(text))
    for i, heading in enumerate(headings):
        key = heading[1].removeprefix("显眼的")
        if key in fields:
            return None
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        fields[key] = text[heading.end():end].strip(" \n\t-*，,。；;")
    who, garment, item = (fields.get(k, "") for k in ("主体", "衣色", "携带物"))
    color = _IMAGE_APPAREL_COLOR.fullmatch(garment)
    if not (_IMAGE_HUMAN.search(who) and _IMAGE_WORN.search(who) and color
            and re.search(_IMAGE_BAG, item)):
        return None
    if (ABSENT.search(who) or ABSENT.search(item) or _IMAGE_NEG_BAG.search(who) or _IMAGE_NEG_BAG.search(item)
            or _IMAGE_HAND_BAG.search(who) or _IMAGE_HAND_BAG.search(item)
            or re.search(r"两[人位名]|多人|另一|另一个", who)):
        return None
    bag_color = _object_tone(item, _IMAGE_BAG)
    described_color = _object_tone(who, _IMAGE_BAG)
    clothing_in_subject = _object_tone(who, _IMAGE_TOP)
    if (bag_color and described_color and not _tone_agreement(bag_color, described_color)
            or clothing_in_subject and not _tone_agreement(clothing_in_subject, color[1])):
        return None
    return color[1], bag_color, who + "，" + item


def _image_evidence(upper, lower, declared):
    if not declared:
        return 0
    up,lo=_subject(upper.split("下图",1)[0]),_subject(lower.split("上图",1)[0])
    if not up or not lo or _GENERIC_IMAGE.fullmatch(up) or _GENERIC_IMAGE.fullmatch(lo):
        return 0
    if UNKNOWN.search(up) or UNKNOWN.search(lo):
        return 0
    if ((_IMAGE_SUBFIELD.search(up) or _IMAGE_SUBFIELD.search(lo))
            and (re.search(_IMAGE_BAG, up) or re.search(_IMAGE_BAG, lo))):
        left, right = _labelled_bag_side(up), _labelled_bag_side(lo)
        if not left or not right:
            return 0
        clothing = _tone_agreement(left[0], right[0])
        bag = _tone_agreement(left[1], right[1])
        same_style = (bool(CROSS.search(left[2])) == bool(CROSS.search(right[2]))
                      and bool(TWO_STRAPS.search(left[2])) == bool(TWO_STRAPS.search(right[2])))
        # The two wearing relations and garments can support a partial match
        # even when the model provides no bag color, or the colors differ.
        return min(declared, clothing, (bag or 1) if same_style else 1)
    top_up,top_lo=(_object_tone(s,_IMAGE_TOP) for s in (up,lo))
    bag_up,bag_lo=(_object_tone(s,_IMAGE_BAG) for s in (up,lo))
    def worn(s):
        return bool(_IMAGE_WORN.search(s) and not _IMAGE_NEG_BAG.search(s) and not _IMAGE_HAND_BAG.search(s))
    wears = worn(up), worn(lo)
    if wears[0] or wears[1]:
        if wears[0]!=wears[1] or _IMAGE_NEG_BAG.search(lo):
            return 0
        garment=_tone_agreement(top_up,top_lo)
        if garment==0:
            return 0
        if bag_up and bag_lo and not _tone_agreement(bag_up,bag_lo):
            return 1  # worn bags and related clothing, but different bag colors
        if not (bag_up and bag_lo) and not (TWO_STRAPS.search(up) and TWO_STRAPS.search(lo)):
            return 0
        if (bool(CROSS.search(up)) != bool(CROSS.search(lo)) or
                bool(TWO_STRAPS.search(up)) != bool(TWO_STRAPS.search(lo))):
            return min(1, declared, garment)
        return min(declared,garment)
    if re.search(_IMAGE_BAG,up) or re.search(_IMAGE_BAG,lo):
        # A named bag alone does not establish either side's carrying relation.
        return 0
    # A shirt color must not hide a conflict in what the subject holds.
    held_up, held_lo = ([m[0] for m in _IMAGE_HELD.finditer(s)] for s in (up,lo))
    for noun in _IMAGE_OBJECTS:
        a = any(re.search(noun,part) for part in held_up)
        b = any(re.search(noun,part) for part in held_lo)
        if a != b:
            return 0
    # Two shirts may suffice for an apparel reference without a bag, even
    # when the model does not describe the person's identity or surroundings.
    if top_up or top_lo:
        return min(declared,_tone_agreement(top_up,top_lo))
    for noun in _IMAGE_OBJECTS:
        if re.search(noun,up) and re.search(noun,lo):
            agreement=_tone_agreement(_object_tone(up,noun),_object_tone(lo,noun))
            if agreement:
                return min(declared,agreement)
    # Other object names can still match a concrete colored noun verbatim.
    colored = re.compile(rf"(?:{_IMAGE_TONE})(?:色的|色|的)?([\u4e00-\u9fff]{{2,6}})")
    for match in colored.finditer(up):
        noun=match[1].strip("的")
        if (len(noun)>=2 and match.group() in lo and not re.search(
                r"人物|物品|特征|东西|墙|地板|门框|光线|背景|环境|柜子|房间|走廊|人站|色相",noun)):
            return min(1,declared)
    return 0


def _image_grade(answer):
    # Discard empty template repetitions. A later empty example must never
    # override an earlier supported or explicitly negative observation.
    fields={}
    assessments=[]
    headings=list(_IMAGE_HEADER.finditer(answer))
    for i,h in enumerate(headings):
        k={"参考图":"上图","候选图":"下图"}.get(h[1],h[1])
        val=answer[h.end():headings[i+1].start() if i+1<len(headings) else None].strip(" .。；;，,\n\t*")
        if k!="等级":
            if k=="上图":
                fields={}
            fields[k]=val
            continue
        if not fields.get("上图") or not fields.get("下图"):
            continue
        upper,lower=fields["上图"],fields["下图"]
        fields={}
        if _GENERIC_IMAGE.fullmatch(_subject(upper)) or _GENERIC_IMAGE.fullmatch(_subject(lower)):
            continue
        votes=set(re.findall(r"(?<![0-9])([012])(?![0-9])",val))
        if not votes or not re.match(r"^[012](?![0-9])",val):
            continue
        if re.match(r"^[12](?:级|分)?(?:[：: ]*)(?:不同|不符合|不清楚|不相似|相反)",val):
            assessments.append(0)
            continue
        if len(votes)>1:
            # Copied scale alternatives are no explicit vote. At most a partial
            # match may be recovered from two specific, compatible descriptions.
            declared=1 if votes == {"1","2"} else 0
        else:
            declared=int(next(iter(votes)))
        assessments.append(_image_evidence(upper,lower,declared))
    if not assessments:
        raise _Unparsed("模型没有给出两幅图的具体可见依据")
    return min(assessments)


def _grade(answer, ctx):
    if ctx.kind == 'deep':
        value=re.sub(r'\s+','',answer.replace('**','')).strip('。.!！；;，, ')
        value=re.sub(r'^(?:答案|选择|选项)(?:是|为|[:：])?','',value)
        value=value.translate(str.maketrans('ＡＢＣＤ','ABCD')).upper()
        votes={'A':2,'A是':2,'A符合':2,'是':2,'是的':2,'符合':2,
               'B':0,'B否':0,'B不符合':0,'否':0,'不是':0,'不符合':0,
               'C':1,'C看不清':1,'看不清':1,'不清楚':1,'不确定':1,'无法确定':1}
        if value not in votes:raise _Unparsed('没有可解读的明确匹配选项')
        return votes[value]
    if ctx.kind=="image":
        return _image_grade(answer)
    if ctx.kind in ("hands","worn","attributes"):
        if NO_PEOPLE.fullmatch(answer):
            return 0
        fields = ("包体","包带","手中") if ctx.kind=="worn" else ("上衣","背包","手中")
        if ctx.kind=="worn" and ctx.color:
            fields = ("上衣", *fields)
        complete = [r for r in _rows(answer,fields) if all(k in r for k in fields)]
        if not complete:
            raise _Unparsed("模型未给出一名人物的完整可见证据")
        if ctx.kind=="worn":
            return max(min(_worn_grade(r),_color_grade(r["上衣"],ctx.color) if ctx.color else 2) for r in complete)
        if ctx.kind=="attributes":
            return max(_attribute_grade(r,ctx) for r in complete)
        return 2 if any(_visible(r["手中"]) and PACKAGE.search(r["手中"]) and
                        not (NEGATED.search(r["手中"]) or NOT_HELD_PACKAGE.search(r["手中"])) for r in complete) else 0
    names = ("依据","等级")
    records = _rows(answer,names)
    if len(records)!=1 or not all(k in records[0] for k in names):
        raise _Unparsed("模型未按要求给出视觉依据和等级")
    row = records[0]
    grade = re.fullmatch(r"([012])(?:级|分|[（(]?(?:均相似|均明确|明确符合|部分相似|较相似|部分符合|可见部分符合|不同或不清|矛盾或不清|不同|不清|不符合)[）)]?)?",row["等级"].replace(" ",""))
    if grade is None:
        raise _Unparsed("模型等级无法解析")
    if not int(grade[1]):
        return 0
    for key in names[:-1]:
        if (UNKNOWN.search(row[key]) or len(row[key])<3 or
                re.fullmatch(r"(?:看?起来)?(?:符合|相似|相同|匹配|一样|有人|一个人|人物|是的|一致)(?:条件)?",row[key])):
            return 0
    if ctx.kind=="text" and NEGATED.search(row["依据"]):
        query = ctx.prompt.partition("。只写：")[0]
        if not NEGATED.search(query):
            return 0
    return int(grade[1])


def judge_candidate(runner, context, image_bytes, cancelled, *, on_evidence=None):
    """Return 0/1/2; decoding, execution and cancellation errors propagate."""
    if cancelled():
        raise InterruptedError("检索已取消")
    source = image_bytes
    if context.kind=="image":
        if context.reference_digest and hashlib.sha256(image_bytes).digest() == context.reference_digest:
            if on_evidence is not None:
                on_evidence({"grade": 2, "method": "same_image", "same_image": True, "parsed": True,
                             "answer": "上传原图与候选证据的 SHA-256 完全一致，确认为同一张图。"})
            return 2
        candidate = _display_image(image_bytes)
        panel = Image.new("RGB",(448,448),(124,116,104))
        for picture, start in ((context.reference,0),(candidate,226)):
            panel.paste(picture,((448-picture.width)//2,start+(222-picture.height)//2))
        out = io.BytesIO()
        panel.save(out,format="PNG",compress_level=1)
        source = out.getvalue()
    with runner.resident_image() as ready:
        if not ready:
            raise SearchMatchError("视觉模型尚未处于可用热状态")
        if cancelled():
            raise InterruptedError("检索已取消")
        result = runner.ask(source,context.prompt,cancelled=cancelled)
    if cancelled():
        raise InterruptedError("检索已取消")
    answer = result.get("answer") if isinstance(result,dict) else None
    if not isinstance(answer,str) or not answer.strip():
        raise SearchMatchError("模型未返回可读的候选证据")
    try:
        grade = _grade(answer.strip(),context)
        parsed = True
    except _Unparsed:
        grade, parsed = 0, False
    if on_evidence is not None:
        on_evidence({"grade":grade,"method":context.kind,"parsed":parsed,"answer":answer[:1000],
                     **{k:result[k]for k in ('model','native_pid','executed','inference_ms')if k in result}})
    return grade
