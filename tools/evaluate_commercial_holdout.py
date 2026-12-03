#!/usr/bin/env python3
"""Isolated native acceptance run through the production index/search methods.

Refuses to compete with the running camera service. No customer database is opened.
The caller must restore the service after this bounded maintenance operation.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(key,'1')
ROOT=Path(os.environ.get('EA_DEMO_ROOT',Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(ROOT))


def evaluate(manifest, predictions):
    """Accepted-only production order. Standard Recall@5 uses all known positives."""
    output=[]
    for query in manifest['queries']:
        ranked=predictions[query['id']]
        pos=set(query['positive']);neg=set(query['negative']);unknown=set(query['unknown'])
        returned=set(ranked);tp=len(returned&pos);fp=len(returned&neg)
        precision=tp/(tp+fp) if tp+fp else (0.0 if pos else None)
        recall=tp/len(pos) if pos else None
        f1=2*precision*recall/(precision+recall) if pos and precision+recall else (0.0 if pos else None)
        top=ranked[:5]
        output.append(dict(id=query['id'],text=query['text'],positives=len(pos),negatives=len(neg),
            accepted=len(ranked),true_positive=tp,false_positive=fp,unknown_returned=len(returned&unknown),
            precision=precision,recall=recall,f1=f1,false_positive_rate=fp/len(neg) if neg else None,
            precision_at_5_lower=len(set(top)&pos)/5 if pos else None,
            recall_at_5=len(set(top)&pos)/len(pos) if pos else None,
            unknown_at_5=len(set(top)&unknown),ranked=ranked))
    return output


def task_probes(corpus, service, clip, runtime):
    """Actual native routing/detection over scripted photo transitions, not live-video accuracy."""
    from internvl_agent import InternVLAgent
    from dialogue_task import interpret_task
    from live_rules import LiveRuleSession,LiveVerifier
    rows=[];native=[]
    class Log:
        def record(self,kind,camera,message,**proof):
            native.append(dict(camera=camera,message=message,**proof))
    verifier=LiveVerifier(runtime,Log());agent=InternVLAgent(runner=runtime.runner)
    cases=[
        ('presence','有人出现提醒我',22371),('dwell','有人停留3秒提醒我',22371),
        ('vehicle_entry','车辆进入区域提醒我',509008),('vehicle_dwell','车辆停留3秒提醒我',509008),
        ('dog','狗进入区域提醒我',364636),('cat','猫进入区域提醒我',501523),
        ('bicycle','自行车进入区域提醒我',492937),
        ('left','笔记本电脑留下3秒提醒我',37740),('removed','笔记本电脑被拿走2秒提醒我',37740),
        ('same_person','穿蓝色上衣拿手机的人出现提醒我',334309),
    ]
    try:
        for key,text,image_id in cases:
            camera='isolated-'+key;row=dict(id=key,instruction=text,source_image=f'{image_id:012}.jpg')
            def intent(value):
                with runtime.foreground_model() as runner:
                    return agent.task_intent(value,runner=runner,cancelled=runtime.foreground_cancelled,structured_rules=True)
            decision=interpret_task(text,camera,[{'id':camera,'name':'测试区域'}],intent,existing_tasks=[],max_active=4)
            row['agent']=decision
            if not decision.get('accepted'):
                row['passed']=False;rows.append(row);continue
            session=LiveRuleSession(decision['plan'],service,clip,verifier,camera=camera,generation=0,alive=lambda:True)
            empty_id=364636 if key in ('left','removed') else 37740
            empty=(corpus/'images'/f'{empty_id:012}.jpg').read_bytes()
            positive=(corpus/'images'/f'{image_id:012}.jpg').read_bytes()
            sequence=[empty]*2+[positive]*8+[empty]*4
            events=[];trace=[]
            for offset,image in enumerate(sequence):
                found=session.observe(image,dict(offset=offset,timestamp=1700010000+offset,task_interval_seconds=1))
                events.extend((offset,e) for e in found)
                # Only the harness waits. Production remains asynchronous and
                # retains the original source frame while native evidence arrives.
                futures=[x['future'] for x in session.requests.values()]
                futures += [x['future'] for jobs in session.parcel_jobs.values() for x in jobs]
                for future in futures:
                    if not future.done():future.result(timeout=15)
                trace.append(dict(offset=offset,state=session.state.status,observations=session.last_observations))
            row.update(triggers=[dict(offset=t,label=e['label'],evidence_offsets=[f['offset'] for f in e['evidence']]) for t,e in events],
                       detector_calls=session.detector_calls,image_calls=session.image_calls,trace=trace)
            row['passed']=len(events)==1 and all(t>=2 for t,e in events)
            rows.append(row)
            print(json.dumps({'task_probe':key,'passed':row['passed'],'triggers':len(events)}),flush=True)
    finally:verifier.close()
    return dict(label='Native component regression using scripted static-photo transitions; not independent live temporal footage or customer accuracy',cases=rows,native_calls=native)


def image_probes(corpus, store, mapping):
    import io
    from PIL import Image
    raw=(corpus/'image_queries.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=(corpus/'image_queries.sha256').read_text().strip():
        raise RuntimeError('Sealed image-query cases changed')
    spec=json.loads(raw);results=[]
    for case in spec['queries']:
        with Image.open(corpus/'images'/case['file'])as source:
            for variant,image in [('full',source.copy()),('target_crop',source.crop(case['roi']))]:
                encoded=io.BytesIO();image.convert('RGB').save(encoded,format='JPEG',quality=94)
                started=time.monotonic();response=store.search_candidates(image=encoded.getvalue())
                ranked=[mapping[h['id']] for h in response['hits']if mapping[h['id']]!=case['reference']]
                positives=set(case['positive']);unknown=set(case['unknown']);found=0;sum_precision=0
                for rank,item in enumerate(ranked,1):
                    if item in positives:
                        found+=1;sum_precision+=found/rank
                results.append(dict(id=case['id'],variant=variant,positive_count=len(positives),
                    average_precision_lower=sum_precision/len(positives) if positives else None,
                    recall_at_5=len(set(ranked[:5])&positives)/len(positives) if positives else None,
                    precision_at_5_lower=len(set(ranked[:5])&positives)/5,
                    unknown_at_5=len(set(ranked[:5])&unknown),ranked=ranked,
                    isolated_component_ms=round((time.monotonic()-started)*1000,1)))
    return dict(purpose=spec['purpose'],image_queries_sha256=hashlib.sha256(raw).hexdigest(),
                metrics='Self excluded; category-level relevance only; unknowns counted pessimistically in AP/P@5 lower bounds',cases=results)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--corpus',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--task-probes',action='store_true');args=ap.parse_args()
    active=subprocess.run(['systemctl','is-active','--quiet','ea6530-semantic-demo']).returncode==0
    if active:raise RuntimeError('Stop camera service first; acceptance must not instantiate duplicate models')
    corpus=args.corpus.resolve();out=args.out.resolve()
    if out.exists():raise RuntimeError('Use a new output directory; never overwrite an inspected acceptance run')
    raw=(corpus/'manifest.json').read_bytes();manifest=json.loads(raw)
    if hashlib.sha256(raw).hexdigest()!=(corpus/'manifest.sha256').read_text().strip():
        raise RuntimeError('Sealed labels changed')
    for item in manifest['items']:
        if hashlib.sha256((corpus/'images'/item['file']).read_bytes()).hexdigest()!=item['sha256']:
            raise RuntimeError('Source image changed: '+item['id'])
    out.mkdir(parents=True,mode=0o700)
    from clip_backend import ClipBackend
    from event_store import EventStore
    from visual_jobs import ForegroundCompute,AgentRuntime
    from structured_engine.live_service import StructuredIndexService
    os.environ['EA_VLM_KEEP_WARM']='1'
    clip=ClipBackend('ea6530-npu',model_dir=ROOT/'models'/'clip-d-extend-a16w8')
    runtime=AgentRuntime(ForegroundCompute(),mode='coexist',start=False)
    service=None;receipts=[];mapping={};failures=[]
    def save(name,data):
        (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    def predictions():
        result={}
        for q in manifest['queries']:
            response=service.search_structured(q['text'])
            if response is None:
                raise RuntimeError('Expected structured route: '+q['id'])
            result[q['id']]=[mapping[row['id']] for row in response['candidate_rows']]
        return result
    try:
        runtime.prepare_before_capture()
        if runtime.runner is None or runtime.residency_status()['state']!='ready':
            raise RuntimeError('Native warmup failed; do not evaluate partial/unavailable models')
        store=EventStore(out/'isolated-index',clip)
        # Disable orchestration threads only. Model, crop, fusion, persistence and
        # accepted-only search methods are exactly those deployed in production.
        with patch.object(StructuredIndexService,'_start_workers'):
            service=StructuredIndexService(store,clip,runtime)
        for i,item in enumerate(manifest['items'],1):
            image=(corpus/'images'/item['file']).read_bytes();stamp=1700000000+i
            start=time.monotonic();vector=clip.image(corpus/'images'/item['file'])
            event=dict(event_type='motion',source_kind='holdout',state='recorded',reason='isolated static benchmark',
                thresholds={},scores={},camera_name='Independent static corpus',start=stamp,end=stamp,peak=stamp,
                start_offset=0,end_offset=0,peak_offset=0,alerts=[],
                evidence=[dict(timestamp=stamp,offset=0,vector=vector,scores={},jpeg=image)])
            # Placeholder container is never played or presented as temporal proof.
            eid=store.save_event('holdout',event,b'\0\0\0\x14ftypisom\0\0\0\0isom')
            mapping[eid]=item['id']
            if not service.index_event_stage1(eid):raise RuntimeError('Stage1 failed: '+item['id'])
            receipts.append(dict(id=item['id'],event_id=eid,stage1_ms=round((time.monotonic()-start)*1000,1)))
            save('receipts.json',receipts)
            print(json.dumps({'stage':1,'done':i,'total':len(manifest['items'])}),flush=True)
        stage1=predictions();save('stage1-predictions.json',stage1)
        save('stage1-metrics.json',evaluate(manifest,stage1))
        save('stage1-records.json',copy.deepcopy(service.records))
        for i,row in enumerate(receipts,1):
            start=time.monotonic()
            try:
                ok=service.enrich_event_stage2(row['event_id'])
                row['stage2_complete']=bool(ok or service.records[row['event_id']].get('stage',1)>=2)
                if not row['stage2_complete']:failures.append({'id':row['id'],'error':'incomplete'})
            except Exception as exc:
                row['stage2_complete']=False;failures.append({'id':row['id'],'error':type(exc).__name__})
            row['stage2_ms']=round((time.monotonic()-start)*1000,1)
            save('receipts.json',receipts);save('failures.json',failures)
            print(json.dumps({'stage':2,'done':i,'total':len(receipts),'ms':row['stage2_ms'],'ok':row['stage2_complete']}),flush=True)
        stage2=predictions();save('stage2-predictions.json',stage2)
        save('stage2-metrics.json',evaluate(manifest,stage2));save('stage2-records.json',service.records)
        with store.db() as db:
            memo=[dict(row) for row in db.execute('SELECT * FROM structured_vlm_memo')]
        save('native-memo.json',memo)
        if (corpus/'image_queries.json').is_file():save('image-similarity.json',image_probes(corpus,store,mapping))
        if args.task_probes:save('task-regressions.json',task_probes(corpus,service,clip,runtime))
        hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
            'structured_engine/live_service.py','structured_engine/hybrid_search.py','structured_engine/person_features.py',
            'structured_engine/indexer.py','clip_backend.py','visual_jobs.py','vlm_runtime/contract.py',
            'structured_engine/parser_repair.py','live_rules.py','rule_state.py','internvl_agent.py','detection_rules.py')}
        save('run.json',dict(label='Isolated native static holdout; not live temporal/physical-camera proof',
            manifest_sha256=hashlib.sha256(raw).hexdigest(),clip_model=clip.model_id,
            visual_model=str(runtime.runner.model_dir),warmup=runtime.residency_status(),
            index_status=service.status(),failures=failures,production_source_sha256=hashes,
            metrics='Accepted-only order; standard Recall@5; fixed-denominator P@5 lower; unknown judgments explicit'))
    finally:
        if service is not None:service.close()
        runtime.close();clip.close()


if __name__=='__main__':main()
