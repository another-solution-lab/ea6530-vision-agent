#!/usr/bin/env python3
"""Read-only resource and real HTTP search sampling on an already configured board."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import time
from urllib.request import Request,urlopen

SNAPSHOT=r'''
import json,pathlib,re,os
p=pathlib.Path('/sys/fs/cgroup/system.slice/ea6530-semantic-demo.service')
cpu=dict(line.split()for line in (p/'cpu.stat').read_text().splitlines())
fields=list(map(int,pathlib.Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
mem=pathlib.Path('/proc/meminfo').read_text()
profile=pathlib.Path('/sys/kernel/debug/viplite/dev0/mem_profile').read_text()
values=re.search(r'^\s*\|\s*(0x[0-9a-fA-F]+)\s*\|',profile,re.M)
temps=[]
for f in pathlib.Path('/sys/class/thermal').glob('thermal_zone*/temp'):
 try:temps.append(float(f.read_text())/1000)
 except OSError:pass
print(json.dumps(dict(cpu_usec=int(cpu['usage_usec']),system_ticks=sum(fields),idle_ticks=fields[3]+fields[4],
 cpus=os.cpu_count(),memory_mib=int((p/'memory.current').read_text())/1048576,
 available_mib=int(re.search(r'MemAvailable:\s+(\d+)',mem)[1])/1024,
 npu_mib=int(values[1],16)/1048576 if values else None,temperature=max(temps)if temps else None)))
'''


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--ssh-config',required=True)
    ap.add_argument('--base',default='http://192.0.2.105:8765')
    ap.add_argument('--seconds',type=int,default=3600);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();args.out.parent.mkdir(parents=True,exist_ok=True)
    ssh=['ssh','-F',args.ssh_config,'-o','ProxyJump=none','-o','ProxyCommand=none',
         '-o','ControlMaster=no','-o','ControlPath=none','-o','BatchMode=yes','ea-uu-target']
    def call(route,body=None,image=False):
        raw=body if image else json.dumps(body).encode()if body is not None else None
        req=Request(args.base+route,data=raw,headers={'Content-Type':'image/jpeg'if image else'application/json','X-Demo':'1'})
        start=time.monotonic()
        with urlopen(req,timeout=30)as r:result=json.load(r)
        return result,round((time.monotonic()-start)*1000,1)
    reference=None;start=time.monotonic();last=None;next_query=0;rows=[];queries=[];errors=[];startup=[]
    while time.monotonic()-start<args.seconds:
        loop=time.monotonic();row={'at':time.time(),'elapsed':round(loop-start,1)}
        try:
            status,ms=call('/api/status')
            if status.get('startup'):
                startup.append({'elapsed':row['elapsed'],'status':status['startup'],'status_ms':ms})
                time.sleep(.5)
                continue
            row.update(status_ms=ms,cameras=status['cameras'],tasks=status['tasks'],index=status['structured_index'],warm=status['visual_warmup'])
            metrics=json.loads(subprocess.check_output(ssh+['python3 -c '+shlex.quote(SNAPSHOT)],text=True,timeout=12));row['resources']=metrics
            if last:
                dt=loop-last[0];old=last[1]
                metrics['service_cpu_percent']=round((metrics['cpu_usec']-old['cpu_usec'])/(dt*1e6*metrics['cpus'])*100,2)
                total=metrics['system_ticks']-old['system_ticks'];idle=metrics['idle_ticks']-old['idle_ticks']
                metrics['system_cpu_percent']=round((1-idle/max(total,1))*100,2)
            last=(loop,metrics)
            if row['elapsed']>=next_query:
                if reference is None:
                    event=next((e for e in status['events']if not e['camera_name'].startswith('验收回放-')),status['events'][0])
                    reference=urlopen(args.base+event['image'],timeout=8).read()
                for text in ('穿黑色衣服且戴帽子的人','拿箱子的人','背包的人','有机动车出现的画面'):
                    result,latency=call('/api/search',{'text':text});queries.append({'at':time.time(),'query':text,'ms':latency,'hits':len(result['hits']),'state':result.get('ranking',{}).get('state'),'method':result.get('ranking',{}).get('method'),'timings':result.get('timings')})
                result,latency=call('/api/upload-image',reference,image=True)
                queries.append({'at':time.time(),'query':'image','ms':latency,'hits':len(result['hits']),'state':result.get('ranking',{}).get('state'),'method':result.get('ranking',{}).get('method'),'timings':result.get('timings')})
                next_query=row['elapsed']+60
            rows.append(row)
        except (OSError,ValueError,KeyError,subprocess.SubprocessError)as exc:
            errors.append({'at':time.time(),'error':type(exc).__name__,'detail':str(exc)[:180]})
        args.out.write_text(json.dumps({'label':'2 physical cameras plus 6 RTSP replays; task mix recorded in each sample',
            'duration_requested':args.seconds,'samples':rows,'queries':queries,'errors':errors,'startup_samples':startup},ensure_ascii=False,indent=2))
        if len(rows)%6==1:print(json.dumps({'elapsed':row['elapsed'],'samples':len(rows),'errors':len(errors),'index':row.get('index'),'resources':row.get('resources')},ensure_ascii=False),flush=True)
        time.sleep(max(.1,10-(time.monotonic()-loop)))
    print('Observation complete; inspect source continuity, queues, latency and errors before acceptance.',flush=True)


if __name__=='__main__':main()
