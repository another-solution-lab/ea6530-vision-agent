"""Lossless visual intent and target-independent observations for optional deep search."""
from dataclasses import dataclass,field
import re,unicodedata
from structured_engine.query_parser import parse_query,COLOR_TOKEN_TO_CANON
from vlm_runtime.contract import plain

PROMPTS={
 'upper':'此人的上衣主要是什么颜色？只写颜色，不清写不清。',
 'lower':'此人的裤子或裙子主要是什么颜色？只写颜色，不清写不清。',
 'bag_color':'此人携带的包主要是什么颜色？只写颜色，不清写不清。',
 'bag':'此人的包是双肩包、斜挎包还是手提包？没有写无，不清写不清，只写一种。',
 'bag_relation':'此人正背着包、手提包，还是包在旁边？只写背着/手提/旁边/无包/不清。',
 'parcel_relation':'纸箱是此人手拿或抱着，还是放在旁边？只写手拿/怀抱/旁边/未见/不清。',
 'hat':'此人头上是什么？只写帽子/衣服兜帽/无帽/不清之一。',
 'view_direction':'此人的脸部朝向是什么？只写正面/侧面/背面/遮挡/不清。',
 'glasses':'此人戴着眼镜吗？只写戴眼镜/未戴/眼睛看不清。',
 'hands':'此人手里或贴耳处拿着什么？只写物品名称，空手写无，看不清写不清。',
 'phone_use':'此人手机的位置是什么？只写贴耳/看屏/手拿/无手机/不清之一。',
 'gender':'此人的外观性别特征是什么？只写男/女/不清。',
 'age':'此人的外观年龄段是什么？只写儿童/青年/中年/老年/不清。',
}
INTENT=re.compile(r'^(?:(?:我想要?|我需要|能不能|可不可以)?(?:请|麻烦)?(?:帮我|替我|给我)?(?:查一查|查查|搜一下|搜搜|找一找|找一下|找找|找出|查找|查询|搜索|检索|查看|看看|找)(?:一下|一下子)?[，,：: ]*)+')
TEMPORAL=re.compile(r'放下|拿走|取走|送达|进来|进去|进入|离开|出去|出来|停留|徘徊|逗留|超过|持续|倒下|摔倒|跌倒|打架')

@dataclass(frozen=True)
class DeepIntent:
 original:str
 visual:str
 checks:tuple=()
 person:bool=False
 final_check:bool=True
 temporal:bool=False

 def snapshot(self):
  return {'visual':self.visual,'conditions':[name for name,_ in self.checks],
          'same_person':self.person,'temporal_uncertain':self.temporal}


def compile_intent(text, *, visual=None):
 original=plain(unicodedata.normalize('NFKC',str(text)))
 visual=INTENT.sub('',original if visual is None else plain(visual)).strip('。.!！?？ ')
 visual=re.sub(r'^(?:有没有|是否有|有无)','',visual).strip()
 visual=re.sub(r'(?:的)?(?:相关)?(?:图片|照片|画面|视频片段)(?:给我看看|给我看)?$','',visual).strip()
 if not visual:raise ValueError('请描述要找的画面，例如穿红色上衣且背包的人。')
 parsed=parse_query(visual);checks=[]
 for key,value in parsed.person_attrs.items():
  if key in ('upper','lower','hat','glasses','gender','age'):checks.append((key,value))
 if re.search(r'双肩|书包|背包|背着.*包|斜挎|斜跨|手提包|拎包',visual):
  bag='sling' if re.search('斜[挎跨]',visual)else 'handbag' if re.search('手提包|拎包',visual)else 'backpack'
  checks.append(('bag',bag))
  if re.search('背着|身背|背包的人|斜挎|斜跨',visual):checks.append(('bag_relation','worn'))
  elif re.search('手提|拎包|提包',visual):checks.append(('bag_relation','held'))
 bag_color=re.search(r'(?P<color>'+ '|'.join(re.escape(t)for t in sorted(COLOR_TOKEN_TO_CANON,key=len,reverse=True)) +r')色?(?:的)?(?:双肩包|背包|斜挎包|包)',visual)
 if bag_color:checks.append(('bag_color',COLOR_TOKEN_TO_CANON[bag_color['color']]))
 if re.search(r'(?:拿|抱|搬|捧|提|持).{0,8}(?:纸箱|纸盒|箱子|快递箱|包裹)',visual):checks.extend([('hands','parcel'),('parcel_relation','held')])
 if re.search(r'(?:拿|用|看|玩|持|举|打|接).{0,6}(?:手机|电话)',visual):checks.append(('hands','phone'))
 if re.search(r'(?:打|接)电话',visual):checks.append(('hands','phone'))
 if re.search(r'(?:拿|撑|打|持|举).{0,5}(?:雨伞|伞)',visual):checks.append(('hands','umbrella'))
 if re.search(r'(?:拿|抱|持|用).{0,5}(?:笔记本|电脑)',visual):checks.append(('hands','laptop'))
 if re.search(r'打电话|接电话',visual):checks.append(('phone_use','ear'))
 person=bool(checks or re.search('人|穿|戴|拿着|抱着',visual))
 # Cover the literal supported grammar. Unrecognised qualifiers retain a final
 # full-language check; no silent dropping of exclusions, actions or relationships.
 residual=visual
 patterns=[r'深蓝|浅蓝|藏青|藏蓝|深灰|浅灰|米白|卡其|橙黄|橘黄|粉红|'+ '|'.join(sorted(COLOR_TOKEN_TO_CANON,key=len,reverse=True)),
  r'色|上衣|下装|衣服|外套|卫衣|衬衫|长袖|短袖|裤子|长裤|短裤|裙子|连衣裙',
  r'眼镜|墨镜|帽子|帽|双肩包|书包|背包|斜挎包|斜跨包|手提包|手机|纸箱|纸盒|箱子|快递箱|包裹|雨伞|笔记本电脑|电脑|电话',
  r'一个|一名|一位|同一个|人员|男人|女人|男性|女性|男子|女子|年轻人|青年|老人|老年|中年|儿童|小孩|人',
  r'穿着|穿|戴着|戴|背着|背|身背|斜挎|斜跨|拿着|拿|抱着|抱|手里|手中|手上|正在|正|用|看|玩|持|举|搬|捧|提|贴耳|打|接',
  r'且|并且|并|同时|还|而且|和|的|有|着|了|在|是|一件|一副|一顶|一只|一个|[，,、；;。!！?？\s]']
 for pattern in patterns:residual=re.sub(pattern,'',residual)
 color_count=len(re.findall('|'.join(re.escape(t)for t in sorted(COLOR_TOKEN_TO_CANON,key=len,reverse=True)),visual))
 if color_count>sum(k in ('upper','lower','bag_color')for k,v in checks):residual+='颜色限定'
 # Disjunction and negated clothing cannot be compiled as a same-subject AND.
 if re.search(r'或者|或|不穿|没穿|未穿|不是|并非',visual):checks=[];residual=visual
 if re.search(r'两个人|两个(?:穿|戴|拿|背|站|坐|不同|男|女|年轻|老人)|两名|两位|另一个|另一人|分别|一人|没有人|无人|空无一人',visual):
  checks=[];person=False;residual=visual
 temporal=bool(TEMPORAL.search(visual))
 return DeepIntent(original,visual,tuple(dict.fromkeys(checks)),person,not checks or bool(residual),temporal)


def recall_queries(intent):
 """Bounded soft recall expansion; never invent conditions or remove the full query."""
 queries=[intent.visual]
 if len(intent.checks)<2:return queries
 colors={'red':'红色','blue':'蓝色','black':'黑色','white':'白色','gray':'灰色','green':'绿色','yellow':'黄色','orange':'橙色','brown':'棕色','pink':'粉色','purple':'紫色'}
 for kind,value in intent.checks:
  text=None
  if kind=='bag':text={'backpack':'背着双肩包的人','sling':'背着斜挎包的人','handbag':'手提包的人'}.get(value)
  elif kind=='hands':text={'phone':'拿手机的人','parcel':'拿着纸箱的人','umbrella':'撑伞的人','laptop':'拿着笔记本电脑的人'}.get(value)
  elif kind in ('upper','lower')and value in colors:text='穿'+colors[value]+('上衣的人'if kind=='upper'else'裤子的人')
  elif kind in ('hat','glasses')and value is True:text='戴'+('帽子的人'if kind=='hat'else'眼镜的人')
  if text and text not in queries:queries.append(text)
  if len(queries)==4:break
 return queries


def observation(kind,answer):
 """Parse explicit short facts; an echoed scale or speculative explanation stays unknown."""
 value=answer.replace('**','').strip().strip('。.!！；; ')
 value=re.sub(r'^(?:上衣|下装|包|帽子|眼部|物品|答案|颜色|背法)[=：:]','',value).strip()
 if kind=='view_direction':
  if re.search(r'不清|不确定|可能|似乎|无法',value):return None
  found=set(re.findall(r'正面|侧面|背面|遮挡',value))
  return {'正面':'front','侧面':'side','背面':'back','遮挡':'occluded'}.get(next(iter(found)))if len(found)==1 else None
 if kind=='glasses':
  if len(value)>20:
   if re.search(r'不清|不确定|无法|可能|似乎|好像|推测',value):return None
   clauses=[c for c in re.split(r'[。\n]',value)if re.search(r'人|图中|答案|结论',c)]
   positive=False;negative=False
   for clause in clauses:
    stripped,count=re.subn(r'(?:没有|未|没)(?:戴着?|佩戴)(?:一副)?眼镜|无眼镜','',clause)
    negative=negative or bool(count)
    positive=positive or bool(re.search(r'(?:戴着?|佩戴)(?:一副)?眼镜',stripped))
   return positive if positive!=negative else None
  yes=bool(re.match(r'^(?:是的|是|有)[，,。 ]*',value))
  no=bool(re.match(r'^(?:不是|否)[，,。 ]*',value))
  if yes and re.search(r'没戴|未戴|无眼镜|没有.*眼镜',value):return None
  if no and re.search(r'(?<!没)(?<!未)戴着?眼镜',value):return None
  value=re.sub(r'^(?:是的|是|有|否)[，,。 ]*','',value)
  if not value:return True if yes else False if no else None
 if kind=='bag' and len(value)>20:
  definite=[];uncertain=set();negated=set()
  def bag_types(clause):
   return {'backpack'if x in ('双肩包','双肩背包','书包')else 'handbag'if x=='手提包'else 'sling'
           for x in re.findall(r'双肩(?:背)?包|斜[挎跨]包|手提包|单肩包|书包',clause)}
  # Option definitions are not observations about this person. Some native
  # answers append a glossary after an otherwise clear, subject-bound answer.
  prose=re.sub(r'((?:答案|结论)(?:是|为)?[：:]?)\s*\n\s*',r'\1',value)
  for clause in re.split(r'[。\n]',prose):
   if re.match(r'\s*(?:[-*•]|\d+[.、])?\s*(?:双肩(?:背)?包|斜[挎跨]包|手提包|单肩包|书包)\s*[：:]',clause):continue
   if re.search(r'如果|假如|例如|通常|一般|选项',clause):continue
   if re.search(r'不清|不确定|无法|未知',clause):return None
   if re.search(r'可能|似乎|好像|推测|猜',clause):uncertain.update(bag_types(clause));continue
   negative=re.search(r'(?:不是|并非|没有).{0,6}(双肩(?:背)?包|斜[挎跨]包|手提包|单肩包|书包)',clause)
   if negative:negated.update(bag_types(negative[0]));continue
   if not re.search(r'图中|图片中|此人|这个人|该人|这个包|该包|答案|结论|可以判断|可以确定|因此|所以',clause):continue
   if not re.search(r'是|背着|携带|身背',clause):continue
   definite.extend(bag_types(clause))
  confirmed=set(definite)
  return definite[0]if len(confirmed)==1 and not uncertain-confirmed and not negated&confirmed else None
 if kind=='bag_relation':
  if re.search(r'可能|似乎|不清|无法|不知道|也许|不是|并非',value):return None
  worn=bool(re.search(r'背着|身背|肩背|斜挎|在.{0,5}(?:背上|背部|肩上)|位于.{0,8}(?:背上|背部|肩上)',value))
  held=bool(re.search(r'手提|手拎|手里拿|手中拿',value))
  aside=bool(re.search(r'放在.{0,5}(?:旁边|地上)|包在旁边',value))
  if sum((worn,held,aside))==1:return 'worn'if worn else 'held'if held else 'aside'
 if kind=='hands'and len(value)>20:
  carrier=[c for c in re.split(r'[。\n]',value)if re.search(r'手中|手里|耳边|手上|拿着|贴耳|使用手机',c)and not re.search(r'不清|不确定|可能|似乎|好像|推测|没有|未见|未拿',c)]
  found=set()
  for clause in carrier:
   for word,label in [('手机','phone'),('纸箱','parcel'),('雨伞','umbrella'),('笔记本电脑','laptop'),('手提包','bag')]:
    if word in clause:found.add(label)
  return found or None
 if re.search(r'不清|不确定|无法|未知|可能|似乎|好像|推测|猜',value)or len(value)>20:return None

 if kind in ('upper','lower','bag_color'):
  value=re.sub(r'^(?:此人|这个人|该人)(?:的)?','',value)
  value=re.sub(r'^(?:上衣|下装|裤子|裙子)?(?:主要|主色|颜色)*(?:是|为)?','',value)
  tokens=re.findall('|'.join(re.escape(k)for k in sorted(COLOR_TOKEN_TO_CANON,key=len,reverse=True)),value)
  colors={COLOR_TOKEN_TO_CANON[k]for k in tokens}
  residual=re.sub('|'.join(re.escape(k)for k in sorted(COLOR_TOKEN_TO_CANON,key=len,reverse=True)),'',value)
  residual=re.sub(r'色|浅|深|主要|是|的|和|、|，|,| ','',residual)
  return colors if colors and not residual else None
 # Normalise harmless short factual wrappers, never strip a negation or an
 # extra clause. The resulting entire value still has to be a known category.
 value=re.sub(r'^(?:此人|这个人|这人|该人|中央人物|图中人物|人物|他|她)(?:的)?','',value)
 if kind=='bag':
  # Native short answers also use a relative clause. Preserve the explicit
  # class rather than sending an already answered frame through more views.
  value=re.sub(r'^(?:所)?(?:携带|使用|背着|手提|手拎)(?:的)?包(?:是|为)','',value)
  value=re.sub(r'^(?:此|这个|该)包(?:是|为)','',value)
 if kind in ('bag','bag_relation','parcel_relation','hat','glasses','hands','phone_use','gender','age'):
  # Do not eat a complete factual category such as the hands answer "包".
  value=re.sub(r'^(?:头上|眼部|手中|手里|手上|耳边|携带的包|包)(?:的)?(?=.+)','',value)
  value=re.sub(r'^(?:正在)?(?:主要是|戴着的是|戴的是|携带的是|携带的|携带|背着的是|背的是|拿着的是|是|有|戴着|佩戴|背着|身背|拿着|持有|手持)','',value)
  value=re.sub(r'^(?:一个|一只|一部|一台|一副|一顶)','',value)
  if kind in ('bag','hat','glasses','hands'):
   value=re.sub(r'^(?:黑色|白色|红色|蓝色|黄色|灰色|棕色|橙色|绿色)(?:的)?','',value)
  if kind in ('hat','glasses'):
   value=re.sub(r'^(?:没有|没|未)(?:戴着?|佩戴)','无',value)
 mapping={
  'bag':{'双肩包':'backpack','双肩背包':'backpack','书包':'backpack','背包':'backpack','斜挎包':'sling','斜跨包':'sling','单肩包':'sling','手提包':'handbag','手拎包':'handbag','无包':'none','没有包':'none','无':'none'},
  'bag_relation':{'背部':'worn','背上':'worn','背着':'worn','手提':'held','肩侧':'worn','肩上':'worn','胸前':'worn','手里':'held','手中':'held','身旁地上':'aside','地上':'aside','旁边':'aside','未见':'none'},
  'parcel_relation':{'手拿或怀抱':'held','手拿':'held','怀抱':'held','手里':'held','手中':'held','放在旁边':'aside','旁边':'aside','地上':'aside','未见':'none','未见纸箱':'none','没有纸箱':'none'},
  'hat':{'帽子':True,'有帽子':True,'戴帽子':True,'鸭舌帽':True,'棒球帽':True,'衣服兜帽':False,'兜帽':False,'连帽':False,'无帽子':False,'连帽衫':False,'衣服的兜帽':False,'无帽':False,'没有帽子':False,'无':False},
  'glasses':{'无框眼镜':True,'黑框眼镜':True,'眼镜':True,'有眼镜':True,'戴眼镜':True,'未戴':False,'没戴':False,'无眼镜':False,'没有眼镜':False,'未戴眼镜':False,'无':False},
  'hands':{'手机':'phone','电话':'phone','纸箱':'parcel','纸盒':'parcel','箱子':'parcel','包':'bag','背包':'bag','雨伞':'umbrella','伞':'umbrella','笔记本电脑':'laptop','笔记本':'laptop','其它':'other','其他':'other','空手':'none','无':'none','没有':'none'},
  'phone_use':{'贴耳':'ear','看屏':'screen','手拿':'held','无手机':'none'},
  'gender':{'男':'male','男性':'male','女':'female','女性':'female'},
  'age':{'儿童':'child','青年':'young','中年':'middle','老年':'elderly'},
 }
 if kind=='hands':
  parts=re.split(r'[、，,和/]+',value);values=[mapping[kind].get(v.strip())for v in parts]
  return set(values) if values and all(v is not None for v in values)else None
 return mapping.get(kind,{}).get(value)


def fact_matches(kind,value,target):
 if value is None:return None
 if kind=='hands':return target in value
 if kind in ('upper','lower','bag_color'):
  return bool(target in value or target in ('orange','yellow') and value & {'orange','yellow'})
 return value==target
