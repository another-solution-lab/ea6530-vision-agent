#!/usr/bin/env python3
"""Exercise real task creation on one explicitly owned replay camera, then remove own rules."""
import argparse
import json
from pathlib import Path
import sys
import time
from urllib.request import Request,urlopen

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from detection_rules import compile_rule


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',default='http://192.0.2.105:8765')
    ap.add_argument('--owned',type=Path,required=True);ap.add_argument('--physical',type=Path,required=True)
    ap.add_argument('--camera',required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    owned=json.loads(args.owned.read_text())
    if args.camera not in {x['id']for x in owned}:raise ValueError('Not an owned replay camera')
    def call(route,body=None):
        req=Request(args.base+route,data=json.dumps(body).encode()if body is not None else None,
                    headers={'X-Demo':'1','Content-Type':'application/json'})
        with urlopen(req,timeout=45)as response:return json.load(response)
    def status():
        value=call('/api/status')
        if value.get('startup'):return None
        return value
    start=time.monotonic();state=None
    while state is None and time.monotonic()-start<90:
        try:state=status()
        except OSError:pass
        if state is None:time.sleep(1)
    if state is None:raise RuntimeError('Device did not become ready')
    camera=next(c for c in state['cameras']if c['id']==args.camera)
    if not camera['name'].startswith('验收回放-'):raise ValueError('Replay ownership label changed')
    if any(t['camera_id']==args.camera for t in state['tasks']):raise ValueError('Target already has a task')
    result={'purpose':'Real native Agent/API creation and executor receipts on an owned replay; not a broad language accuracy benchmark','cases':[]}
    for owner in json.loads(args.physical.read_text()):
        task=next((t for t in state['tasks']if t['camera_id']==owner['id']),None)
        if task and task['instruction']==owner['instruction'] and task['plan']==compile_rule(owner['instruction']):
            call('/api/task/delete',{'camera_id':owner['id']})
    cases=[
        ('presence','有人出现提醒我',True),('dwell','有人停留3秒提醒我',True),
        ('vehicle_entry','车辆进入区域提醒我',True),('vehicle_dwell','车辆停留3秒提醒我',True),
        ('dog','狗进入区域提醒我',True),('cat','猫进入区域提醒我',True),
        ('bicycle','自行车进入区域提醒我',True),('left','笔记本电脑留下3秒提醒我',True),
        ('removed','笔记本电脑被拿走2秒提醒我',True),('same_person','穿蓝色上衣拿手机的人出现提醒我',True),
        ('customer_delivery','帮我看一下如果有快递到了提醒我',True),
        ('customer_compound','如果有人穿黑色衣服戴帽子就通知我',True),
        ('alarm','明天早上八点提醒我开会',False),('fight','有人打架时提醒我',False),('count','有三个人时提醒我',False),
    ]
    current=None
    def remove_current():
        if current is not None:
            task=next((t for t in call('/api/status')['tasks']if t['camera_id']==args.camera),None)
            if task and task['instruction']==current:call('/api/task/delete',{'camera_id':args.camera})
    try:
        for key,text,expected in cases:
            current=text;started=time.monotonic();created=call('/api/task',{'camera_id':args.camera,'text':text})
            row=dict(id=key,instruction=text,expected_accepted=expected,creation_ms=round((time.monotonic()-started)*1000,1),result=created)
            interpretation=created.get('interpretation',{})
            row['passed']=(created.get('accepted') is expected and
                (interpretation.get('executed')is True if expected else
                 interpretation.get('reason')=='unsupported_capability' and not created.get('plan')))
            if created.get('accepted'):
                deadline=time.monotonic()+(18 if key=='presence' else 6)
                while time.monotonic()<deadline:
                    state=call('/api/status');task=next(t for t in state['tasks']if t['camera_id']==args.camera)
                    row['execution']=task.get('execution')
                    if key=='presence':
                        history=call('/api/alerts?order=time&limit=30')['items']
                        row['new_alerts']=[a for a in history if a['camera_id']==args.camera and a.get('label')=='人物出现']
                        if row['new_alerts']:break
                    elif (task.get('execution') or {}).get('loaded'):break
                    time.sleep(.5)
            remove_current();current=None
            result['cases'].append(row);args.out.parent.mkdir(parents=True,exist_ok=True)
            args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
            print(json.dumps({'case':key,'accepted':created.get('accepted'),'passed':row['passed'],'ms':row['creation_ms'],
                              'outputs':created.get('interpretation',{}).get('outputs')}),flush=True)
    finally:remove_current()


if __name__=='__main__':main()
