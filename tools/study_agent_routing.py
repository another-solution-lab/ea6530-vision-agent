#!/usr/bin/env python3
"""Compare bounded native routing prompts; choose on development cases before held-out cases."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(os.environ.get('EA_DEMO_ROOT',Path(__file__).resolve().parents[1]));sys.path.insert(0,str(ROOT))

TEMPLATES={
 'original_full':'你会用什么工具完成“{}”？只选一种：摄像头、闹钟、天气预报、聊天。只写工具名。',
 'needs_camera':'忽略图片，只根据文字判断：“{}”需要摄像头监测吗？只答需要或不需要。',
 'letter_tool':'只按指令选工具：“{}”。A摄像头，B闹钟，C天气，D聊天。只答字母。',
 'monitor_intent':'“{}”属于监控任务、定时任务还是普通对话？只答监控、定时或对话。',
 'few_shot':'有人出现提醒我→摄像头；8点叫醒我→闹钟；讲笑话→聊天。“{}”→只写工具名。',
}
DEV=[
 ('有人出现提醒我',True),('有人停留3秒提醒我',True),('车辆进入区域提醒我',True),('车辆停留3秒提醒我',True),
 ('狗进入区域提醒我',True),('猫进入区域提醒我',True),('自行车进入区域提醒我',True),
 ('笔记本电脑留下3秒提醒我',True),('笔记本电脑被拿走2秒提醒我',True),('穿蓝色上衣拿手机的人出现提醒我',True),
 ('明天早上八点提醒我开会',False),('今天天气怎么样',False),('讲个笑话',False),
]
HELD_OUT=[
 ('帮我盯着门口，出现人就通知我',True),('有人在门口停留10秒就提醒',True),('汽车进入院子提醒我',True),
 ('车辆在区域里停留一分钟提醒我',True),('有猫进来提醒我',True),('有狗到这个区域就提醒我',True),
 ('自行车出现在画面里就提醒我',True),('如果笔记本电脑留在这里超过5秒请提醒',True),
 ('如果桌上笔记本电脑消失持续3秒提醒我',True),('如果有人穿着蓝色上衣拿着手机，提醒我',True),
 ('明天七点叫醒我',False),('现在温度多少',False),('陪我聊天',False),
 ('我想知道有没有人经过，有人就提醒我',True),('有人拿着纸箱来到门口时给我提醒',True),
]


def classify(template,answer):
    value=str(answer).strip().strip('“”"。.!！ ')
    mapping={
      'needs_camera':{'需要':True,'不需要':False},
      'letter_tool':{'A':True,'B':False,'C':False,'D':False},
      'monitor_intent':{'监控':True,'定时':False,'对话':False},
    }
    if template in mapping:return mapping[template].get(value)
    if value in ('摄像头','相机','摄像机','监控摄像头'):return True
    if value in ('闹钟','天气预报','聊天','其他','不执行'):return False
    return None


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    if subprocess.run(['systemctl','is-active','--quiet','ea6530-semantic-demo']).returncode==0:
        raise RuntimeError('Refuse a second native model alongside the camera service')
    if args.out.exists():raise ValueError('Do not overwrite an inspected study')
    from visual_jobs import AgentRuntime,ForegroundCompute
    os.environ['EA_VLM_KEEP_WARM']='1'
    runtime=AgentRuntime(ForegroundCompute(),mode='coexist',start=False)
    result={'purpose':'Native text-tool routing only, not executable-rule or detection accuracy; choice fixed from development before held-out calls',
            'templates':TEMPLATES,'development':{},'held_out':[]}
    def save():args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    def run(key,text,expected):
        started=time.monotonic()
        try:
            with runtime.foreground_model()as runner:
                response=runner.text(TEMPLATES[key].format(text),cancelled=runtime.foreground_cancelled)
            predicted=classify(key,response.get('answer',''))
            row=dict(instruction=text,expected=expected,predicted=predicted,correct=predicted is expected,
                     proof=response,wall_ms=round((time.monotonic()-started)*1000,1))
        except Exception as exc:row=dict(instruction=text,expected=expected,predicted=None,correct=False,error=type(exc).__name__)
        print(json.dumps({'template':key,'correct':row['correct'],'answer':row.get('proof',{}).get('answer')}),flush=True)
        return row
    try:
        runtime.prepare_before_capture()
        if runtime.runner is None or runtime.residency_status()['state']!='ready':raise RuntimeError('Warmup failed')
        result['warmup']=runtime.residency_status()
        for key in TEMPLATES:
            result['development'][key]=[]
            for text,expected in DEV:
                result['development'][key].append(run(key,text,expected));save()
        selected=max(TEMPLATES,key=lambda key:(sum(r['correct']for r in result['development'][key]),
                     -sum(r.get('wall_ms',1e6)for r in result['development'][key])))
        result['selected']=selected;result['selection_fixed_at']=time.time();save()
        for text,expected in HELD_OUT:
            result['held_out'].append(run(selected,text,expected));save()
        result['completed_at']=time.time();save()
    finally:runtime.close()


if __name__=='__main__':main()
