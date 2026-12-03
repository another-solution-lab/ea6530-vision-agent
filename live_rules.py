"""Shared real vision resources and bounded asynchronous evidence for executable rules."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import io
import math
import re
import threading
import time

import numpy as np
from PIL import Image, ImageStat

from event_detector import image_vector
from rule_state import RuleState, in_zone
from structured_engine.indexer import fuse_person_attributes
from structured_engine.person_features import (
    analyze_garment_colors, bind_items_to_persons, filter_person_boxes,
    make_crop_bytes, parse_vlm_person_answer, VLM_CARRY_VERIFY_PROMPT,
)

ITEM_LABEL = {'cell phone':'phone', 'laptop':'laptop','backpack':'backpack','handbag':'handbag',
              'umbrella':'umbrella','suitcase':'suitcase'}
ITEM_CN = {'phone':'手机','laptop':'笔记本电脑','backpack':'背包','handbag':'手提包',
           'umbrella':'伞','suitcase':'行李箱','parcel':'纸箱或快递袋'}
PARCEL_PROMPT = '此人正拿着或抱着纸箱/快递袋吗？A是；B空手、普通包或物品在旁；C看不清。只答字母。'
PARCEL_BANK = ('一个人手里拿着纸箱','一个人双手抱着快递箱','一个人拎着快递袋',
               '一个人空着双手','一个人背着背包','纸箱放在地上而人空手')


def parcel_answer(text):
    value = text.replace('**','').strip().strip('。.!！ \n')
    choice=re.fullmatch(r'(?:选择|答案是|答案[:：])?\s*([ABC])',value.upper())
    if choice:return {'A':True,'B':False,'C':None}[choice[1]]
    if value in ('A是','A是的'):return True
    if value in ('B空手','B空手、普通包或物品在旁','B空手、普通包或物品在旁；'):return False
    if re.search('不清|不确定|可能|没有|没拿|未见|不是',value):
        return None if re.search('不清|不确定|可能',value) else False
    if value in ('纸箱','快递袋') or re.fullmatch(r'(?:手里|手中|手上)?(?:拿着|抱着|提着)?(?:一个|一只)?(?:纸箱|快递袋)',value):
        return True
    # The native 64-token model also returns complete sentences. Require an
    # explicit same-person hand/arm relation, never a bare mention in the scene.
    if re.fullmatch(r'(?:(?:这个|这名|该)?(?:人|男子|男人|女人|女子)的?)?(?:手里|手中|手上|怀里)(?:有|拿着|抱着|提着|拎着)(?:一个|一只)?(?:纸箱|快递袋)(?:和(?:一个|一只|一些)?(?:纸箱|快递袋|文件))?',value):
        return True
    if value in ('普通包','其他物品','空手','无','没有'):
        return False
    return None


def presence_answer(text, item=None):
    value = text.strip().strip('。.!！ \n')
    if value in ('有','纸箱','快递袋'):return True
    if value in ('无','没有','没有物品'):return False
    if item:
        match=re.fullmatch(r'(?:区域内|画面中|图中)?(没有|未见|有)(?:一个|一台|一部|一只|一把)?'+re.escape(item),value)
        if match:return match[1]=='有'
    return None


def vehicle_answer(text):
    value=text.strip().strip('。.!！ \n')
    value=re.sub(r'^(?:车辆类型[:：]|图中车辆是|这是一辆|这是|图中是)','',value)
    return {'燃油摩托车':'motor_vehicle','电动自行车':'non_motor_vehicle'}.get(value)


class LocalTracks:
    """Per-camera IoU/center association, not cross-camera identity or face recognition."""
    def __init__(self):
        self.rows={};self.sequence=0

    @staticmethod
    def overlap(a,b):
        inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        area=lambda q:max(0,q[2]-q[0])*max(0,q[3]-q[1])
        return inter/max(1e-9,area(a)+area(b)-inter)

    def update(self, detections, offset):
        self.rows={k:v for k,v in self.rows.items()if offset-v['last']<=4}
        used=set();out=[]
        for d in sorted(detections,key=lambda r:r['score'],reverse=True):
            box=d['norm_bbox'];best=None;best_score=0
            for key,old in self.rows.items():
                if key in used or old['raw_label']!=d['label']:continue
                overlap=self.overlap(box,old['bbox'])
                if overlap>.15 and overlap>best_score:best,best_score=key,overlap
            if best is None:self.sequence+=1;best=self.sequence
            old=self.rows.get(best)
            movement=math.inf if old is None else math.hypot((box[0]+box[2]-old['bbox'][0]-old['bbox'][2])/2,
                                                           (box[1]+box[3]-old['bbox'][1]-old['bbox'][3])/2)
            stationary=old is not None and movement<.015
            obj={**d,'track_id':best,'raw_label':d['label'],'bbox':box,'pixel_bbox':d['bbox'],
                 'stationary':stationary,'attributes':{},'carrying':[],'carry_known':False}
            self.rows[best]={**obj,'last':offset};used.add(best);out.append(obj)
        return out


class LiveVerifier:
    """At most four outstanding candidates, one shared hot model, no per-frame model queue."""
    def __init__(self, runtime, log=None):
        self.runtime=runtime;self.log=log;self.stop=threading.Event()
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='live-evidence')
        self.slots=threading.BoundedSemaphore(4)

    def submit(self, camera, image, prompt, alive):
        if self.stop.is_set() or not self.slots.acquire(blocking=False):return None
        def run():
            try:
                if self.stop.is_set() or not alive():return None
                started=time.monotonic()
                with self.runtime.foreground_model(wait_seconds=8) as runner:
                    if not alive():return None
                    result=runner.ask(image,prompt,cancelled=lambda:self.stop.is_set() or self.runtime.foreground_cancelled())
                if result.get('executed') is not True or not str(result.get('answer') or '').strip():return None
                if self.log is not None:
                    self.log.record('rule',camera,'任务候选证据已分析',model=result.get('model'),
                                    native_pid=result.get('native_pid'),answer=result['answer'][:300],
                                    ms=round((time.monotonic()-started)*1000,1),executed=True)
                return result
            except (RuntimeError,OSError,ValueError,InterruptedError,TimeoutError):
                return None
            finally:self.slots.release()
        try:return self.pool.submit(run)
        except RuntimeError:self.slots.release();return None

    def close(self):
        self.stop.set();self.pool.shutdown(wait=False,cancel_futures=True)


def trusted_attributes(fused):
    result={}
    for part in ('upper','lower'):
        vals=sorted(fused.get(part+'_probs',{}).items(),key=lambda p:p[1],reverse=True)
        if vals and vals[0][1]>=.65 and (len(vals)<2 or vals[0][1]-vals[1][1]>=.15):result[part]=vals[0][0]
    for name in ('hat','glasses'):
        p=fused.get(name+'_prob',.5)
        if p>=.8:result[name]=True
        elif p<=.2:result[name]=False
    p=fused.get('male_prob',.5)
    if p>=.8:result['gender']='male'
    elif p<=.2:result['gender']='female'
    ages=sorted(fused.get('age_probs',{}).items(),key=lambda p:p[1],reverse=True)
    if ages and ages[0][1]>=.7:result['age']=ages[0][0]
    return result


class LiveRuleSession:
    def __init__(self, plan, shared, clip, verifier, *, camera, generation, alive, checkpoint=None, save_checkpoint=None):
        self.state=RuleState(plan);self.plan=self.state.plan;self.shared=shared;self.clip=clip;self.verifier=verifier
        self.camera=camera;self.generation=generation;self.alive=alive;self.tracker=LocalTracks()
        self.requests={};self.features={};self.last_offset=-math.inf;self.cursor=0
        self.image_calls=0;self.detector_calls=0;self.loaded=False;self.error='';self.parcel_vectors=None
        self.region_sample=None;self.region_sequence=0
        self.last_observations=[];self.last_quality=None
        self.pending_frames=deque();self.parcel_jobs={};self.evaluated_offset=None
        self.state.restore(checkpoint)
        self.save_checkpoint=save_checkpoint
        self.saved_checkpoint=checkpoint
        self.latest_checkpoint=None

    def persist_checkpoint(self):
        checkpoint=self.latest_checkpoint
        if checkpoint is not None and self.save_checkpoint and checkpoint!=self.saved_checkpoint and self.alive():
            self.save_checkpoint(checkpoint)
            self.saved_checkpoint=checkpoint

    def status(self):
        return {'loaded':self.loaded,'state':self.state.status if self.loaded else 'starting',
                'detector_calls':self.detector_calls,'image_calls':self.image_calls,
                'verification_pending':sum(not q['future'].done() for q in self.requests.values())+sum(not j['future'].done() for jobs in self.parcel_jobs.values()for j in jobs),'error':self.error,
                'sample_offset':self.last_offset if math.isfinite(self.last_offset)else None,
                'transition_ready':self.state.armed,'clear_observations':self.state.empty_samples,
                'observations':self.last_observations,'quality':self.last_quality,
                'evidence_waiting_frames':len(self.pending_frames),'evaluated_offset':self.evaluated_offset}

    def _image(self,jpeg):
        self.image_calls+=1;return image_vector(self.clip,jpeg)

    def _answer(self,key,jpeg,prompt,offset,ttl=10):
        q=self.requests.get(key)
        if q is not None:
            if not q['future'].done():return None
            if q['future'].cancelled():return None
            value=q['future'].result()
            if offset-q['offset']<=ttl:return value.get('answer') if value else None
        if key[0] in ('region','absence') and any(k[0]==key[0] and not v['future'].done() for k,v in self.requests.items()):
            return None
        future=self.verifier.submit(self.camera,jpeg,prompt,self.alive)
        if future is not None:self.requests[key]={'future':future,'offset':offset}
        return None

    def _person(self,obj,raw_persons,spatial,rgb,offset,*,allow_encode=True):
        needed=self.plan['attributes'];carry=self.plan['carry_items']
        if not needed and not carry:return
        key=obj['track_id'];saved=self.features.get(key)
        if key in self.state.triggered:return
        # A notification suppressed by the configured cooldown needs no costly
        # semantic analysis. Basic observations and motion indexing still run.
        if offset-self.state.last_notification<self.plan['cooldown_seconds']:return
        if saved is None or offset-saved['offset']>=2:
            if not allow_encode:return
            body=make_crop_bytes(rgb,obj['pixel_bbox'],pad_x=.08,pad_top=.08,pad_bot=.05)
            body_vec=self._image(body)
            head=make_crop_bytes(rgb,obj['pixel_bbox'],pad_x=.04,pad_top=.08,pad_bot=0,top_frac=.32)
            head_vec=self._image(head) if any(k in needed for k in ('hat','glasses','age')) else body_vec
            colors=analyze_garment_colors(rgb,obj['pixel_bbox'])
            if needed:
                attrs=self.shared.prober.score_person(body_vec,head_vec,*colors)
                probe=self.shared.linear_probe.score(body_vec,head_vec)
                fused=fuse_person_attributes(attrs,None,spatial,{},probe_scores=probe)
            else:fused={}
            saved={'offset':offset,'body':body,'head':head,'vector':body_vec,'fused':fused}
            self.features[key]=saved
        obj['attributes']=trusted_attributes(saved['fused'])
        obj['carrying']=[it for it,sp in spatial.items()if sp['relation']=='strong' and sp['det_score']>=.75]
        # Enlarged crops containing a second person's center cannot establish same-person attributes.
        b=obj['pixel_bbox']
        contaminated=any(p['bbox']!=b and b[0]<(p['bbox'][0]+p['bbox'][2])/2<b[2] and b[1]<(p['bbox'][1]+p['bbox'][3])/2<b[3] for p in raw_persons)
        missing=set(needed)-set(obj['attributes'])
        if missing and not contaminated:
            body_answer=head_answer=''
            if missing-{'hat','glasses'}:
                body_answer=self._answer((key,'body_attributes'),saved['body'],
                    '只描述这个人。上衣=颜色；下装=颜色；性别=男/女/不清；年龄=儿童/青年/中年/老人/不清。',offset,ttl=20)or''
            if missing&{'hat','glasses'}:
                head_answer=self._answer((key,'head_attributes'),saved['head'],
                    '只看这个人的头部。帽子=有/无/不清；眼镜=有/无/不清。',offset,ttl=20)or''
            if body_answer or head_answer:
                values=parse_vlm_person_answer(body_answer,head_answer)
                for attr in missing:
                    if values.get(attr) not in (None,'unknown'):obj['attributes'][attr]=values[attr]
        if contaminated:
            obj['attributes']={};obj['carrying']=[];return
        if any('parcel' in group for group in carry):
            if self.parcel_vectors is None:self.parcel_vectors=np.stack([self.clip.text(s) for s in PARCEL_BANK])
            scores=self.parcel_vectors @ saved['vector'];positive=float(max(scores[:3]));margin=positive-float(max(scores[3:]))
            obj['parcel_gate']={'positive':round(positive,4),'margin':round(margin,4)}
            jobs=[j for j in self.parcel_jobs.get(key,[])if offset-j['offset']<30]
            self.parcel_jobs[key]=jobs
            # CLIP admits the first candidate. A second independently captured
            # observation follows that candidate, even if a partial box makes
            # the later CLIP score weaker. Never apply an old answer to a new frame.
            follow=bool(jobs and offset-jobs[-1]['offset']<=6 and len(jobs)%2==1)
            if (positive>=.20 and margin>=.005 or follow) and len(jobs)<2 and (not jobs or offset-jobs[-1]['offset']>=1):
                fresh=make_crop_bytes(rgb,obj['pixel_bbox'],pad_x=.08,pad_top=.08,pad_bot=.05)
                future=self.verifier.submit(self.camera,fresh,PARCEL_PROMPT,lambda k=key:self.alive()and k not in self.state.triggered)
                if future is not None:
                    job={'future':future,'offset':offset};jobs.append(job);obj['_parcel_future']=future
            # No admission is unknown, not a claim that the person is empty-handed.
        for group in carry:
            if 'parcel' in group or any(it in obj['carrying'] for it in group):continue
            candidates=[it for it in group if it in spatial]
            if not candidates:continue
            item=max(candidates,key=lambda it:spatial[it]['det_score'])
            answer=self._answer((key,item),saved['body'],VLM_CARRY_VERIFY_PROMPT.format(item_cn=ITEM_CN[item]),offset)
            if answer:
                answer=answer.strip().upper()
                if answer.startswith('A'):obj['carrying'].append(item);obj['carry_known']=True
                elif answer.startswith('B'):obj['carry_known']=True

    def observe(self,jpeg,info):
        offset=float(info['offset'])
        # Motion still observes every source sample. Continuous NN task work
        # shares the camera budget, so adding streams cannot multiply it unboundedly.
        interval=min(2.0,max(1.0,float(info.get('task_interval_seconds',1))))
        # Establish/re-arm a transition with a prompt second clear observation.
        # Otherwise a short empty interval can be sampled only once at 0.5 Hz.
        if self.state.empty_samples==1:
            interval=1.0
        # After admitting a parcel candidate, spend one prompt follow-up sample
        # at 1 Hz so a short approach can supply two independent source frames.
        # Each track still admits at most two candidates per 30-second window.
        if any(len(jobs)%2==1 and 0<=offset-jobs[-1]['offset']<=6 for jobs in self.parcel_jobs.values()):
            interval=1.0
        if offset-self.last_offset<interval-1e-8:return []
        self.last_offset=offset
        self.state.max_gap=max(3.1,interval*1.6)
        if self.shared.yolo is None or self.shared.prober is None:
            self.error='检测组件正在准备';return []
        self.loaded=True;self.error=''
        dets,width,height=self.shared.yolo.detect(jpeg,conf_thresh=.30,commercial_only=True)
        self.detector_calls+=1
        people=filter_person_boxes(dets,width,height,min_conf=.45)
        dets=people+[d for d in dets if d['label']!='person' and d['score']>=.45]
        objects=self.tracker.update(dets,offset)
        spatial,_=bind_items_to_persons(dets,people,frame_width=width)
        with Image.open(io.BytesIO(jpeg)) as im:rgb=im.convert('RGB')
        quality=ImageStat.Stat(rgb.resize((64,36)).convert('L')).stddev[0]>3
        # Round-robin at most two per-person feature refreshes per sample. Crowds must
        # not expand the camera workload without bound or starve another camera.
        person_objects=[o for o in objects if o['raw_label']=='person']
        slots=set()
        if person_objects:
            slots={person_objects[(self.cursor+i)%len(person_objects)]['track_id']for i in range(min(2,len(person_objects)))}
            self.cursor=(self.cursor+2)%len(person_objects)
        for obj in objects:
            if obj['raw_label']=='person':
                idx=next(i for i,p in enumerate(people)if p['bbox']==obj['pixel_bbox'])
                self._person(obj,people,spatial[idx],rgb,offset,allow_encode=obj['track_id']in slots)
            elif obj['raw_label'] in ('car','bus','truck'):obj['label']='motor_vehicle'
            elif obj['raw_label']=='bicycle':obj['label']='bicycle' if 'bicycle' in self.plan['targets'] else 'non_motor_vehicle'
            elif obj['raw_label']=='motorcycle':
                crop=make_crop_bytes(rgb,obj['pixel_bbox'],pad_x=.15,pad_top=.15,pad_bot=.1)
                answer=self._answer((obj['track_id'],'vehicle'),crop,'图中车辆属于哪类？只写燃油摩托车、电动自行车或不清楚。',offset,ttl=30)
                if answer and vehicle_answer(answer):obj['label']=vehicle_answer(answer)
            else:obj['label']=ITEM_LABEL.get(obj['raw_label'],obj['raw_label'])
        # Ownership is bound to detected people in this same frame, never inferred from global item presence.
        for obj in objects:
            owners=[p for i,p in enumerate(people)for item,sp in spatial[i].items()
                    if ITEM_LABEL.get(obj['raw_label'])==item and sp['relation']=='strong'
                    and LocalTracks.overlap(obj['pixel_bbox'],sp['box'])>.3]
            if owners:
                obj['owner_track_id']=next((p['track_id'] for p in objects if p['raw_label']=='person' and p['pixel_bbox']==owners[0]['bbox']),None)
        absence_verified=False
        if self.plan['kind'] in ('object_left','object_removed'):
            box=[min(p[0]for p in self.plan['zone']),min(p[1]for p in self.plan['zone']),
                 max(p[0]for p in self.plan['zone']),max(p[1]for p in self.plan['zone'])]
            pixels=[box[0]*width,box[1]*height,box[2]*width,box[3]*height]
            crop=make_crop_bytes(rgb,pixels,pad_x=0,pad_top=0,pad_bot=0)
            sample=np.asarray(rgb.crop(tuple(map(int,pixels))).resize((12,12)).convert('L'),dtype=np.float32)
            if self.region_sample is None or float(np.mean(np.abs(sample-self.region_sample)))>5:
                self.region_sequence+=1;self.region_sample=sample
            digest=self.region_sequence
            if 'parcel' in self.plan['targets']:
                answer=self._answer(('region',digest),crop,'区域内有纸箱或快递袋吗？只写纸箱、快递袋、没有或不清楚。',offset,ttl=30)
                present=presence_answer(answer) if answer else None
                quality=quality and present is not None
                if present is True:
                    objects.append({'track_id':'parcel-zone','label':'parcel','bbox':box,'stationary':True,
                                    'owner_track_id':next((p['track_id']for p in objects if p['label']=='person' and LocalTracks.overlap(p['bbox'],box)>.1),None)})
                absence_verified=present is False
            elif self.plan['kind']=='object_removed' and self.state.baseline and not any(o['label']in self.plan['targets'] and in_zone(o['bbox'],self.plan['zone']) for o in objects):
                item=ITEM_CN[self.plan['targets'][0]]
                answer=self._answer(('absence',digest),crop,f'区域内有{item}吗？只写有、没有或不清楚。',offset,ttl=10)
                absence_verified=presence_answer(answer,item) is False if answer else False
        frame={'offset':offset,'timestamp':float(info['timestamp']),'jpeg':jpeg,
               'keyframe':{k:v for k,v in info.items()if k not in ('jpeg','vector','roi_vector')}}
        self.features={k:v for k,v in self.features.items()if k in self.tracker.rows}
        self.last_quality=quality
        self.last_observations=[{k:o[k]for k in ('track_id','label','bbox','attributes','carrying','carry_known','parcel_gate')if k in o}for o in objects[:6]]
        if len(self.requests)>64:self.requests={k:v for k,v in self.requests.items()if not v['future'].done()}
        self.parcel_jobs={k:v for k,v in self.parcel_jobs.items()if k in self.tracker.rows}
        self.pending_frames.append({'objects':objects,'frame':frame,'quality':quality,
                                    'absence_verified':absence_verified,'received':time.monotonic()})
        triggers=self._drain_frames()
        return [self._event(t) for t in triggers]

    def _drain_frames(self):
        triggers=[]
        while self.pending_frames:
            row=self.pending_frames[0]
            futures=[o['_parcel_future']for o in row['objects']if '_parcel_future'in o]
            expired=len(self.pending_frames)>16 or time.monotonic()-row['received']>15
            if not expired and any(not f.done()for f in futures):break
            self.pending_frames.popleft()
            for obj in row['objects']:
                future=obj.pop('_parcel_future',None)
                if future is None:continue
                raw=future.result() if future.done()and not future.cancelled()and future.exception()is None else None
                answer=raw.get('answer','')if raw else ''
                decision=parcel_answer(answer)if answer else None
                obj['parcel_gate'].update(answer=answer,decision=decision)
                if raw:obj['parcel_gate'].update(model=raw.get('model'),native_pid=raw.get('native_pid'),executed=raw.get('executed'))
                if decision is True:obj['carrying'].append('parcel')
                if decision is not None:obj['carry_known']=True
            self.evaluated_offset=row['frame']['offset']
            row['frame']['rule_evidence']=[{k:o[k]for k in ('track_id','label','attributes','carrying','parcel_gate')if k in o}for o in row['objects']]
            triggers.extend(self.state.observe(row['objects'],row['frame'],quality=row['quality'],absence_verified=row['absence_verified']))
            self.latest_checkpoint=self.state.checkpoint(row['frame'])
        return triggers

    def _event(self,trigger):
        evidence=[]
        for f in trigger['evidence']:
            evidence.append({**f,'vector':self._image(f['jpeg']),
                             'scores':{'source':'live_rule','motion':float(f['keyframe'].get('motion',0)),
                                       'rule_evidence':[o for o in f.get('rule_evidence',[])if o['track_id']==trigger['track_id']]}})
        first,last=evidence[0],evidence[-1]
        label=trigger['label'];offsets=[f['offset']for f in evidence]
        alert={'type':'semantic','generation':self.generation,'label':label,'condition':self.plan['condition'],
               'motion_start':first['timestamp'],'start':first['timestamp'],'end':last['timestamp'],
               'time':last['timestamp'],'peak_offset':last['offset'],'evidence_offsets':offsets,
               'reason':'目标、区域及独立时序证据满足已部署规则',
               'scores':{'rule_kind':self.plan['kind'],'track_id':trigger['track_id'],
                         'duration_seconds':trigger['duration_seconds'],'observations':trigger['observation_count']}}
        return {'event_type':'semantic','state':'recorded','label':label,'reason':alert['reason'],
                'start':first['timestamp'],'end':last['timestamp'],'peak':last['timestamp'],
                'start_offset':first['offset'],'end_offset':last['offset'],'peak_offset':last['offset'],
                'keyframe':last['keyframe'],'evidence':evidence,'alerts':[alert],
                'scores':alert['scores'],'thresholds':{'duration_seconds':self.plan['duration_seconds'],
                                                    'min_observations':self.plan['min_observations']}}
