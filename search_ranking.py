"""Screen a frozen CLIP result in user-requested batches on the shared image engine."""

import logging
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from deep_query import compile_intent
from deep_evidence import subject_views, verify_view, contextual_scene
from structured_engine.vlm_memo import VlmMemo, model_identity
from search_match import prepare_query, prepare_deep_query, judge_candidate

LOG = logging.getLogger(__name__)
MEDIA = re.compile(r"/media/events/([a-f0-9]{32})/((?:frame|crop)-\d+\.jpg)\Z")
ACTIVE = {"queued", "running"}
INITIAL_BATCH_SIZE = 20
MORE_BATCH_SIZE = 10


@dataclass
class Session:
    candidates: list
    context: object
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "queued"
    start: int = 0              # zero-based position of this batch
    end: int = 0                # exclusive
    cursor: int = 0             # first candidate without a committed decision
    last_more_after: int = -1
    batch_added: int = 0
    hits: dict = field(default_factory=dict)
    accepted: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    stop: threading.Event = field(default_factory=threading.Event)
    future: Future = None
    reason: str = ""
    deep_search: bool = False
    query_text: str = ""
    source_id: str = ""
    inference_active: bool = False
    waiting_for_device: bool = False
    scope: dict = field(default_factory=dict)
    unknown_count: int = 0
    image_calls: int = 0
    cache_hits: int = 0
    detail_calls: int = 0
    intent: object = None


@dataclass
class InstantSession:
    """A frozen image/structured ranking, hydrated only as the user requests pages."""
    candidates: list
    method: str
    source_count: int
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "completed"
    start: int = 0
    end: int = 0
    last_more_after: int = -1
    batch_added: int = 0
    visible: list = field(default_factory=list)
    query_text: str = ""
    scope: dict = field(default_factory=dict)
    deep_id: str = ""
    deep_revision: int = 0


class SearchRanking:
    def __init__(self, store, runtime, activity=None, *, evidence_provider=None, memo=None):
        self.store, self.runtime, self.activity = store, runtime, activity
        self.evidence_provider, self.memo = evidence_provider, memo
        self.lock = threading.RLock()
        self.jobs = OrderedDict()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="search-screen")
        self.shutdown = threading.Event()

    def _snapshot(self, job):
        if isinstance(job, InstantSession):
            return dict(id=job.id, state=job.state, method=job.method, percent=100,
                        candidate_count=len(job.candidates), source_count=job.source_count,
                        batch_start=job.start + 1 if job.end > job.start else 0,
                        batch_end=job.end, screened_count=job.end,
                        accepted_count=len(job.visible), batch_added=job.batch_added,
                        has_more=job.state != "cancelled" and job.end < len(job.candidates),
                        result_kind="matched" if job.method == "structured_hybrid" else "similarity",
                        retryable=False, reason="", order=[h["id"] for h in job.visible],
                        hits=list(job.visible), deep_available=bool(job.query_text),
                        search_query=job.query_text, search_scope=dict(job.scope), deep_id=job.deep_id)
        # Stable CLIP order breaks ties between candidates of equal relevance.
        ordered = sorted(job.accepted, key=lambda entry: (-entry[0], entry[1]))
        visible = [entry[2] for entry in ordered if not job.deep_search or entry[0] == 2]
        uncertain = [entry[2] for entry in ordered if job.deep_search and entry[0] == 1]
        if not job.deep_search and job.start == 0 and job.state in ACTIVE:
            for candidate in job.candidates[job.cursor:job.end]:
                hit = job.hits.get(candidate["id"])
                if hit is not None:
                    visible.append(hit)
        total = job.end - job.start
        progress = 100 if job.state == "completed" else (100 * (job.cursor - job.start) // total if total else 0)
        snapshot = dict(id=job.id, state=job.state, method="deep_search" if job.deep_search else "clip_then_internvl_filter", percent=progress,
                    candidate_count=len(job.candidates), batch_start=job.start + 1 if total else 0,
                    batch_end=job.end, screened_count=job.cursor, accepted_count=len(visible),
                    batch_added=job.batch_added, has_more=job.end < len(job.candidates),
                    retryable=job.state == "unavailable", reason=job.reason,
                    order=[h["id"] for h in visible], hits=visible)
        if job.deep_search:
            snapshot.update(deep_search=True, search_query=job.query_text, source_id=job.source_id,
                            search_scope=dict(job.scope), waiting_for_device=job.waiting_for_device,
                            resume_ready=not job.inference_active, unknown_count=job.unknown_count,
                            image_calls=job.image_calls, cache_hits=job.cache_hits, detail_calls=job.detail_calls,
                            uncertain_count=len(uncertain), uncertain_hits=uncertain,
                            intent=job.intent.snapshot() if job.intent else None, exhausted=job.cursor == len(job.candidates))
        return snapshot

    def status(self, jid):
        with self.lock:
            job = self.jobs[jid]
            self.jobs.move_to_end(jid)
            if isinstance(job, dict):
                return dict(job)
            return self._snapshot(job)

    def _instant_page(self, job, size):
        start, end = job.end, min(len(job.candidates), job.end + size)
        page = self.store.ranking_hits(job.candidates[start:end])
        job.start, job.end, job.batch_added = start, end, len(page)
        job.visible.extend(page)

    def register_candidates(self, candidates, *, method, source_count=None, text="", scope=None):
        """Return usable results without acquiring a generative model or queuing a job."""
        frozen = [dict(row) for row in candidates]
        job = InstantSession(frozen, method, len(frozen) if source_count is None else int(source_count))
        job.query_text = str(text).strip()
        job.scope = dict(scope or {})
        with self.lock:
            if self.shutdown.is_set():
                raise RuntimeError("检索服务正在停止，请稍后重试。")
            while len(self.jobs) >= 16:
                oldest = next((k for k, v in self.jobs.items()
                               if isinstance(v, dict) or v.state not in ACTIVE), None)
                if oldest is None:
                    raise RuntimeError("检索引擎正忙，请稍后再试。")
                del self.jobs[oldest]
            self._instant_page(job, INITIAL_BATCH_SIZE)
            self.jobs[job.id] = job
            return self._snapshot(job)

    def _deep_source(self, jid, after):
        source = self.jobs[jid]
        if not isinstance(source, InstantSession) or not source.query_text:
            raise ValueError("深度搜索仅支持文字搜索，请先进行文字搜索。")
        if source.state != "completed" or type(after) is not int or after != source.end:
            raise ValueError("搜索结果已变化，请重新搜索。")
        return source

    def deep_context(self, jid, after):
        """Freeze query/scope before broad recall; a cancelled request cannot launch later."""
        with self.lock:
            source = self._deep_source(jid, after)
            prior = self.jobs.get(source.deep_id)
            if isinstance(prior, Session) and prior.state != 'cancelled':
                return {'existing': self._snapshot(prior)}
            self._admit_deep()
            return dict(text=source.query_text, scope=dict(source.scope), revision=source.deep_revision)

    def deep(self, jid, after, candidates, revision, *, intent=None, scope=None):
        with self.lock:
            source = self._deep_source(jid, after)
            if revision != source.deep_revision:
                raise RuntimeError("本次深度搜索已停止。")
            prior = self.jobs.get(source.deep_id)
            if isinstance(prior, Session) and prior.state != 'cancelled':
                return self._snapshot(prior)
            self._admit_deep()
            self._admit()
            # All in-scope CLIP events remain eligible, including rejected or
            # missing structured attributes. Prefer pictures the operator has not seen.
            visible = {h['id'] for h in source.visible}
            seen = set()
            frozen = []
            for row in candidates:
                if row['id'] not in seen:
                    frozen.append(dict(row)); seen.add(row['id'])
            # Structured facts are a soft priority only. Missing/negative old
            # attributes must never remove an event from deep recall.
            prior_rank = {r['id']:n+1 for n,r in enumerate(source.candidates)} if source.method == 'structured_hybrid' else {}
            for n,row in enumerate(frozen):
                row['deep_priority'] = 1/(60+n+1) + (0.25/(60+prior_rank[row['id']]) if row['id'] in prior_rank else 0)
            frozen.sort(key=lambda row: (row['id'] in visible, -row['deep_priority']))
            intent=intent or compile_intent(source.query_text)
            job = Session(frozen, prepare_deep_query(intent.visual), deep_search=True,
                          query_text=source.query_text, source_id=source.id, scope=dict(source.scope if scope is None else scope),
                          intent=intent)
            while len(self.jobs) >= 16:
                oldest = next((k for k,v in self.jobs.items() if k != jid and
                               (isinstance(v,dict) or v.state not in ACTIVE)), None)
                if oldest is None:raise RuntimeError("检索引擎正忙，请稍后再试。")
                del self.jobs[oldest]
            self._start_batch(job, MORE_BATCH_SIZE)
            self.jobs[job.id] = job
            source.deep_id = job.id
            if self.activity:
                self.activity.record('query',None,'开始深度搜索',search_id=job.id,
                                     source_id=jid,query=source.query_text,scope=job.scope,
                                     candidate_count=len(frozen),unseen_count=len(seen-visible))
            return self._snapshot(job)

    def cancel_deep_source(self, jid):
        with self.lock:
            source = self.jobs[jid]
            if not isinstance(source, InstantSession):raise ValueError("无效的搜索来源")
            source.deep_revision += 1
            if source.deep_id in self.jobs:self.cancel(source.deep_id)
            return self._snapshot(source)

    def pause(self, jid):
        with self.lock:
            job = self.jobs[jid]
            if not isinstance(job, Session) or not job.deep_search:
                raise ValueError("此搜索不支持暂停")
            if job.state in ACTIVE:
                job.stop.set()
                job.state = 'paused'
                if job.future and not job.future.done():job.future.set_result(None)
            return self._snapshot(job)

    def register_completed(self, hits: list, candidate_count: int, method: str = "structured_hybrid") -> dict:
        """Register an instant completed structured ranking snapshot compatible with /api/search/ranking/<id>."""
        jid = uuid.uuid4().hex
        batch_end = min(max(INITIAL_BATCH_SIZE, len(hits)), candidate_count) if candidate_count else 0
        snap = dict(
            id=jid,
            state="completed",
            method=method,
            percent=100,
            candidate_count=int(candidate_count),
            batch_start=1 if batch_end else 0,
            batch_end=batch_end,
            screened_count=batch_end,
            accepted_count=len(hits),
            batch_added=len(hits),
            has_more=False,
            retryable=False,
            reason="",
            order=[h["id"] for h in hits],
            hits=hits,
        )
        with self.lock:
            while len(self.jobs) >= 16:
                oldest = next(
                    (k for k, v in self.jobs.items() if isinstance(v, dict) or v.state not in ACTIVE),
                    None,
                )
                if oldest is None:
                    break
                del self.jobs[oldest]
            self.jobs[jid] = snap
        return snap

    def _admit(self):
        active = sum(
            (not isinstance(j, dict)) and (j.state in ACTIVE)
            for j in self.jobs.values()
        )
        if self.shutdown.is_set() or active >= 3:
            raise RuntimeError("检索引擎正忙，请稍后再试。")

    def _admit_deep(self, exclude=None):
        if any(isinstance(j, Session) and j is not exclude and j.deep_search and
               (j.state in ACTIVE or j.inference_active) for j in self.jobs.values()):
            raise RuntimeError("已有一项深度搜索正在处理，请先暂停或等待完成。")

    def _start_batch(self, job, size):
        start = job.cursor
        stop = min(len(job.candidates), start + size)
        hits = self.store.ranking_hits(job.candidates[start:stop]) if stop > start else []
        job.start, job.end = start, stop
        job.hits = {h["id"]: h for h in hits}
        job.batch_added = 0
        job.trace = []
        if start == stop:
            job.state = "completed"
        else:
            self._launch(job)

    def _launch(self, job):
        job.state, job.reason = "queued", ""
        job.future = Future()
        self.pool.submit(self._step, job)

    def submit(self, candidates, text="", reference=None):
        context = prepare_query(text, reference)
        with self.lock:
            self._admit()
            while len(self.jobs) >= 16:
                oldest = next(
                    k for k, v in self.jobs.items() if isinstance(v, dict) or v.state not in ACTIVE
                )
                del self.jobs[oldest]
            job = Session(candidates, context)
            self._start_batch(job, INITIAL_BATCH_SIZE)
            self.jobs[job.id] = job
            return self._snapshot(job)

    def more(self, jid, after, retry=False):
        with self.lock:
            job = self.jobs[jid]
            self.jobs.move_to_end(jid)
            if isinstance(job, dict):
                return dict(job)
            if not isinstance(after, int) or isinstance(after, bool) or after < 0:
                raise ValueError("无效的续查位置")
            if job.state == "cancelled":
                raise RuntimeError("本次检索已结束，请重新搜索。")
            if isinstance(job, InstantSession):
                if after == job.last_more_after:
                    return self._snapshot(job)
                if after != job.end:
                    raise RuntimeError("检索进度已变化，请刷新本次结果。")
                if job.end < len(job.candidates):
                    self._instant_page(job, MORE_BATCH_SIZE)
                    job.last_more_after = after
                return self._snapshot(job)
            if job.deep_search and job.state == 'paused':
                if after != job.end:raise RuntimeError("检索进度已变化，请刷新本次结果。")
                if job.inference_active:raise RuntimeError("当前画面正在结束处理，请稍后继续。")
                self._admit_deep(job)
                self._admit()
                job.stop.clear()
                self._launch(job)
                return self._snapshot(job)
            if retry:
                if after != job.end:
                    raise RuntimeError("检索进度已变化，请刷新本次结果。")
                if job.state == "unavailable":
                    if job.deep_search:self._admit_deep(job)
                    self._admit()
                    self._launch(job)
                return self._snapshot(job)
            if after == job.last_more_after:
                return self._snapshot(job)
            if after != job.end:
                raise RuntimeError("检索进度已变化，请刷新本次结果。")
            if job.state in ACTIVE:
                return self._snapshot(job)
            if job.state == "unavailable":
                raise RuntimeError("请先重试当前批次。")
            if job.end < len(job.candidates):
                if job.deep_search:self._admit_deep(job)
                self._admit()
                self._start_batch(job, MORE_BATCH_SIZE)
                job.last_more_after = after
            return self._snapshot(job)

    def cancel(self, jid):
        with self.lock:
            job = self.jobs[jid]
            if isinstance(job, dict):
                return dict(job)
            if isinstance(job, InstantSession):
                job.state = "cancelled"
                return self._snapshot(job)
            job.stop.set()
            if job.future and not job.future.done():
                job.future.set_result(None)
            job.state = "cancelled"
            return self._snapshot(job)

    def close(self):
        with self.lock:
            self.shutdown.set()
            for jid in self.jobs:
                self.cancel(jid)
        self.pool.shutdown(wait=True, cancel_futures=True)

    def _judge_image(self, job, image):
        path = MEDIA.fullmatch(image or '')
        if path is None:return 0, {'status':'missing', 'uncertain':True}
        try:
            with self.store.open_media_file(*path.groups()) as handle:raw = handle.read()
        except FileNotFoundError:
            return 0, {'status':'missing', 'uncertain':True}
        deadline = time.monotonic() + 120
        with self.lock:job.waiting_for_device = True
        while not job.stop.is_set():
            if time.monotonic() >= deadline:raise TimeoutError("设备正忙")
            with self.runtime.ranking_model(cancelled=job.stop.is_set) as runner:
                if runner is not None:
                    with self.lock:job.waiting_for_device = False
                    evidence = {}
                    grade = judge_candidate(runner, job.context, raw, on_evidence=evidence.update,
                            cancelled=lambda: self.shutdown.is_set() or self.runtime.ranking_cancelled())
                    if grade not in (0,1,2):raise ValueError("无效的匹配等级")
                    answer = evidence.get('answer','')
                    uncertain = (evidence.get('parsed') is False or grade == 1 or
                                 bool(re.search(r'D|看不清|不清楚|不确定|无法确定',answer)))
                    result = dict(status='screened', parsed=evidence.get('parsed'),
                                  observation=answer[:400], uncertain=uncertain, image=image)
                    if job.deep_search:
                        result.update({k:evidence[k]for k in ('model','native_pid','executed','inference_ms')if k in evidence})
                    return grade,result
            job.stop.wait(.15)
        raise InterruptedError

    def _ask_detail(self, job, raw, question, image, kind, box):
        if job.stop.is_set():raise InterruptedError
        key = None
        if self.memo is not None:
            identity = model_identity(self.runtime.runner.model_dir)
            key = VlmMemo.key(raw, question, 'deep-grounded-v3:'+identity+':'+os.environ.get('EA_VLM_REP_PENALTY','1.12'))
            cached = self.memo.get(key)
            if cached:
                return {**cached, 'executed':False, 'cache_hit':True,
                        'cached_native_pid':cached.get('native_pid'), 'native_pid':None,
                        'cached_inference_ms':cached.get('inference_ms'), 'inference_ms':0.,
                        'image':image,'check_kind':kind,'box':box}
        deadline=time.monotonic()+120
        with self.lock:job.waiting_for_device=True
        while not job.stop.is_set():
            if time.monotonic()>=deadline:raise TimeoutError('设备正忙')
            with self.runtime.ranking_model(cancelled=job.stop.is_set) as runner:
                if runner is not None:
                    with self.lock:job.waiting_for_device=False
                    with runner.resident_image() as ready:
                        if not ready:raise RuntimeError('视觉模型暂不可用')
                        result=runner.ask(raw,question,cancelled=lambda:self.shutdown.is_set()or self.runtime.ranking_cancelled())
                    if result.get('executed')is not True or not str(result.get('answer')or'').strip():
                        raise RuntimeError('本次图像分析未返回可读内容')
                    if key is not None:self.memo.put(key,result)
                    proof={k:result.get(k)for k in ('answer','executed','model','native_pid','inference_ms')}
                    proof.update(cache_hit=False,image=image,check_kind=kind,box=box)
                    with self.lock:job.detail_calls+=1
                    if self.activity:self.activity.record('query',None,'深度搜索细节已分析',search_id=job.id,**proof)
                    return proof
            job.stop.wait(.15)
        raise InterruptedError

    def _judge(self, job, hit):
        if hit is None:return 0, {'status':'missing','uncertain':True,'calls':[]}
        if not job.deep_search:
            return self._judge_image(job, hit.get('matched_image') or hit.get('image'))
        frames=hit.get('deep_frames')or[dict(image=hit.get('matched_source_image')or hit.get('image'),offset=hit.get('matched_offset'))]
        calls=[];best_grade=0;best=None
        for frame in frames:
            if job.stop.is_set():raise InterruptedError
            path=MEDIA.fullmatch(frame['image'])
            if not path:continue
            try:
                with self.store.open_media_file(*path.groups())as handle:raw=handle.read()
            except FileNotFoundError:continue
            views=[]
            if job.intent.person and self.evidence_provider is not None:
                deadline=time.monotonic()+120
                while not job.stop.is_set():
                    evidence=self.evidence_provider(raw,frame['image'],hit['id'])
                    if evidence is not None:
                        with self.lock:job.waiting_for_device=False
                        views=subject_views(raw,evidence.get('persons',[]));break
                    if time.monotonic()>=deadline:raise TimeoutError('设备正忙')
                    with self.lock:job.waiting_for_device=True
                    job.stop.wait(.15)
            if not views:views=[dict(raw=raw,verified_person=False)]
            for view in views:
                if job.stop.is_set():raise InterruptedError
                if job.intent.final_check and 'bbox'in view:view['scene']=contextual_scene(raw,view['bbox'])
                def ask(picture,question,kind,box):
                    return self._ask_detail(job,picture,question,frame['image'],kind,box)
                grade,proof=verify_view(job.intent,view,ask,job.context)
                calls.extend(proof['calls'])
                if grade>best_grade:best_grade=grade;best=(frame,view,proof)
                if grade==2:break
            if best_grade==2:break
        if best:
            frame,view,proof=best
            hit.update(matched_source_image=frame['image'],matched_image=frame['image'],matched_offset=frame.get('offset'),
                       deep_match='clear'if best_grade==2 else 'uncertain',deep_facts=proof['facts'],deep_unclear=proof['unclear'])
            if 'bbox'in view:hit['matched_person']={k:view[k]for k in ('bbox','width','height')}
            if hit.get('media_start_offset')is not None and frame.get('offset')is not None:
                hit['matched_seek']=max(0.,frame['offset']-hit['media_start_offset'])
        return best_grade,dict(status='screened',calls=calls,uncertain=best_grade==1,
                               facts=best[2]['facts']if best else [],unclear=best[2]['unclear']if best else [])

    def _step(self, job):
        # Queue one picture per turn, so another operator can make progress before
        # this entire batch finishes. There is still only one native request at a time.
        try:
            with self.lock:
                if job.stop.is_set():
                    return
                job.state = "running"
                pos = job.cursor
                candidate = job.candidates[pos]
                hit = job.hits.get(candidate["id"])
                job.inference_active = True
            grade, disposition = self._judge(job, hit)
            if job.deep_search and self.activity:
                self.activity.record('query',None,'深度搜索事件已分析',search_id=job.id,
                                     event_id=candidate['id'],grade=grade,
                                     discarded_after_stop=job.stop.is_set(),**disposition)
            with self.lock:
                if job.stop.is_set():
                    return
                if job.deep_search:
                    job.image_calls += sum(r.get('executed') is True for r in disposition.get('calls',[]))
                    job.cache_hits += sum(r.get('cache_hit') is True for r in disposition.get('calls',[]))
                    job.unknown_count += int(grade == 0 and bool(disposition.get('uncertain')))
                if grade:
                    job.accepted.append((grade, pos, hit))
                    job.batch_added += int(not job.deep_search or grade == 2)
                job.trace.append(dict(rank=pos+1, event_id=candidate["id"], grade=grade, **disposition))
                job.cursor = pos + 1
                if job.cursor < job.end:
                    self.pool.submit(self._step, job)
                    return
                job.state = "completed"
                job.hits.clear()
                batch_log = dict(search_id=job.id, first=job.start+1, last=job.end,
                                 new_matches=job.batch_added, total_matches=sum(r[0]==2 for r in job.accepted) if job.deep_search else len(job.accepted), results=job.trace.copy())
                job.future.set_result(None)
        except Exception:
            if not job.stop.is_set():
                LOG.warning("检索批次暂时中断", exc_info=True)
                with self.lock:
                    if not job.stop.is_set():
                        job.state = "unavailable"
                        job.reason = "本批检索暂时中断，可从上次进度继续。"
                        job.future.set_result(None)
            return
        finally:
            with self.lock:
                job.inference_active = False
                job.waiting_for_device = False
        if self.activity:
            self.activity.record("query", None, "本轮深度搜索完成" if job.deep_search else "本批事件检索完成", **batch_log)
