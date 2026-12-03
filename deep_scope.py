"""Resolve unambiguous natural-language scope inside the user's selected bounds."""
from datetime import datetime,timedelta
import re
from zoneinfo import ZoneInfo
from deep_query import INTENT

ZONE=ZoneInfo('Asia/Shanghai')
RELATIVE=re.compile(r'今天|昨天|前天|最近一周|近一周|最近一个月|近一个月|本周|上周')
ABSOLUTE=re.compile(r'(?P<year>20\d{2})[年/-](?P<month>\d{1,2})[月/-](?P<day>\d{1,2})日?')


def resolve_scope(text,scope,cameras=(),*,now=None):
 """Never expand the original camera/time bounds; do not guess ambiguous dates."""
 selected=dict(scope);visual=text;clock=now or datetime.now(ZONE)
 if clock.tzinfo is None:clock=clock.replace(tzinfo=ZONE)
 clock=clock.astimezone(ZONE);day=clock.replace(hour=0,minute=0,second=0,microsecond=0)
 periods=[];spans=[]
 for match in RELATIVE.finditer(text):
  word=match[0]
  if word in ('今天','昨天','前天'):
   start=day-timedelta(days={'今天':0,'昨天':1,'前天':2}[word]);end=start+timedelta(days=1)
  elif '一周'in word:start=clock-timedelta(days=7);end=clock
  elif '月'in word:start=clock-timedelta(days=30);end=clock
  else:
   start=day-timedelta(days=day.weekday())
   if word=='上周':start-=timedelta(days=7)
   end=start+timedelta(days=7)
  periods.append((start.timestamp(),end.timestamp()));spans.append(match.span())
 for match in ABSOLUTE.finditer(text):
  try:start=datetime(int(match['year']),int(match['month']),int(match['day']),tzinfo=ZONE)
  except ValueError as exc:raise ValueError('描述中的日期无效，请核对后重新搜索。')from exc
  periods.append((start.timestamp(),(start+timedelta(days=1)).timestamp()));spans.append(match.span())
 if len(set(periods))>1:
  raise ValueError('描述包含多个时间范围，请用时间选择器确定范围后，输入要找的画面。')
 if periods:
  start,end=periods[0]
  if selected.get('start_ts')is not None:start=max(start,float(selected['start_ts']))
  if selected.get('end_ts')is not None:end=min(end,float(selected['end_ts']))
  if end<=start:raise ValueError('描述中的日期与所选时间没有交集，请调整时间范围。')
  selected.update(start_ts=start,end_ts=end)
  for a,b in sorted(spans,reverse=True):visual=visual[:a]+visual[b:]
 names=[c for c in cameras if len(str(c.get('name')or''))>=2 and str(c['name'])in visual]
 if len({c['id']for c in names})==1:
  camera=names[0]
  if selected.get('camera_id')and selected['camera_id']!=camera['id']:
   raise ValueError('描述中的摄像头与当前选择不一致，请确认摄像头。')
  selected['camera_id']=camera['id'];visual=visual.replace(camera['name'],'')
 visual=INTENT.sub('',visual.strip(' ，,、'))
 if periods:visual=re.sub(r'^(?:我)?(?:之前)?(?:看到|看见|拍到)(?:过|的)?','',visual)
 return visual.strip(' ，,、'),selected
