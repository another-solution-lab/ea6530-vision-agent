"""Same-subject high-resolution views and target-independent visual checks."""
import io,re
from PIL import Image,ImageOps,ImageDraw
from deep_query import PROMPTS,observation,fact_matches

LABELS={'upper':'上衣','lower':'下装','bag_relation':'携包位置','parcel_relation':'纸箱关系','bag_color':'包的颜色','bag':'包','hat':'帽子','glasses':'眼镜','hands':'手中物品','phone_use':'手机位置','gender':'外观性别','age':'外观年龄段'}
WORDS={'red':'红色','blue':'蓝色','black':'黑色','white':'白色','gray':'灰色','green':'绿色','yellow':'黄色','orange':'橙色','brown':'棕色','pink':'粉色','purple':'紫色','backpack':'双肩包','sling':'斜挎包','handbag':'手提包','phone':'手机','parcel':'纸箱','umbrella':'雨伞','laptop':'笔记本电脑','none':'未见','ear':'贴耳','held':'手拿','worn':'背着','aside':'在旁边','screen':'看屏','male':'男性外观','female':'女性外观','young':'青年外观','middle':'中年外观','elderly':'老年外观','child':'儿童外观'}

def _jpeg(im):
 b=io.BytesIO();im.save(b,'JPEG',quality=94);return b.getvalue()


def contextual_scene(raw,box):
 """Keep spatial context while binding the residual question to one person."""
 with Image.open(io.BytesIO(raw))as opened:scene=ImageOps.exif_transpose(opened).convert('RGB')
 ImageDraw.Draw(scene).rectangle(tuple(map(int,box)),outline=(255,0,255),width=max(3,round(max(scene.size)/180)))
 return _jpeg(scene)


def subject_views(raw,proposals):
 with Image.open(io.BytesIO(raw))as opened:rgb=ImageOps.exif_transpose(opened).convert('RGB')
 width,height=rgb.size;views=[]
 for subject in proposals:
  box=subject['bbox'];x0,y0,x1,y1=map(float,box)
  x0=max(0.,min(width,x0));x1=max(0.,min(width,x1));y0=max(0.,min(height,y0));y1=max(0.,min(height,y1));w=x1-x0;h=y1-y0
  if w<8 or h<24:continue
  body=(max(0,int(x0-.30*w)),max(0,int(y0-.08*h)),min(width,int(x1+.30*w)),min(height,int(y1+.05*h)))
  head=(max(0,int(x0-.15*w)),max(0,int(y0-.03*h)),min(width,int(x1+.15*w)),min(height,int(y0+.30*h)))
  neighbours=[p['bbox']for p in proposals if p is not subject]
  overlap=max((max(0,min(x1,b[2])-max(x0,b[0]))*max(0,min(y1,b[3])-max(y0,b[1]))/(w*h)for b in neighbours),default=0.)
  views.append(dict(overlap=overlap,raw=_jpeg(rgb.crop(body)),head=_jpeg(rgb.crop(head)),bbox=[x0,y0,x1,y1],
                    width=width,height=height,head_pixels=head[3]-head[1],verified_person=True))
 return views


def verify_view(intent,view,ask,context):
 """Return a match only when ALL conditions hold on this SAME image and person."""
 facts=[];receipts=[];unknown=[]
 for kind,target in intent.checks:
  if kind in ('hat','glasses') and view.get('head_pixels',0)<32:
   unknown.append(LABELS[kind]+'细节不足');continue
  if kind=='glasses':
   facing=ask(view.get('head',view['raw']),PROMPTS['view_direction'],'view_direction',view.get('bbox'));receipts.append(facing)
   if observation('view_direction',facing.get('answer','')) not in ('front','side'):
    unknown.append('未能清楚看到眼部');continue
  raw=view.get('head',view['raw'])if kind in ('hat','glasses')else view['raw']
  result=ask(raw,PROMPTS[kind],kind,view.get('bbox'));receipts.append(result)
  value=observation(kind,result.get('answer',''));matches=fact_matches(kind,value,target)
  # A torso histogram can measure an occluding backpack rather than clothing.
  # It cannot veto a visible garment observed on this same person's crop.
  if matches is False:return 0,dict(facts=facts,unclear=[],calls=receipts)
  if matches is None:unknown.append(LABELS[kind]+'看不清或未确认')
  else:
   if kind=='hands':val=WORDS.get(target,target)
   else:val='/'.join(WORDS.get(v,v)for v in sorted(value))if isinstance(value,set)else ('有'if value is True else '无'if value is False else WORDS.get(value,str(value)))
   facts.append(LABELS[kind]+'：'+val)
 if intent.final_check:
  picture=view.get('scene',view['raw'])
  question=context.prompt
  if 'scene'in view:question=question.replace('图中有','框内此人符合',1)
  result=ask(picture,question,'full_condition',view.get('bbox'));receipts.append(result)
  from search_match import _grade,_Unparsed
  try:grade=_grade(result.get('answer',''),context)
  except _Unparsed:grade=1
  if grade==0:return 0,dict(facts=facts,unclear=[],calls=receipts)
  if grade!=2:unknown.append('完整条件未确认')
 if view.get('overlap',0)>.20 and len(intent.checks)>1:unknown.append('人物存在遮挡，条件归属待确认')
 if intent.person and not view.get('verified_person'):unknown.append('人物位置未确认')
 if intent.temporal:unknown.append('过程性条件需结合录像确认')
 return (1 if unknown else 2),dict(facts=facts,unclear=unknown,calls=receipts)
