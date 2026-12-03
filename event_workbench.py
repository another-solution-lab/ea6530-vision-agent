"""Runtime for live preview and event-only retrieval on the EA6530."""

from collections import deque, OrderedDict
from contextlib import contextmanager
from functools import lru_cache
import json
import hashlib
import logging
import os
from pathlib import Path
import tempfile
import threading
import time

from camera_registry import Registry, probe
from activity_log import ActivityLog
from capacity import MAX_CAMERAS, MAX_ACTIVE_TASKS
from live_preview import LivePreview
from transport_auto import choose_transport, report_failure
from clip_backend import ClipBackend
from dialogue_task import SCENARIO, interpret_task
from event_detector import PROMPTS, image_vector
from motion_index import MotionIndexer
from event_media import EventMedia
from event_storage import MediaStorageError
from event_store import EventStore
from internvl_agent import InternVLAgent
from media_runtime.spool import buffered_live_frames
from video_pipeline import iter_frames
from visual_jobs import ForegroundCompute, AgentRuntime
from search_ranking import INITIAL_BATCH_SIZE, SearchRanking
from structured_engine.live_service import StructuredIndexService
from live_rules import LiveRuleSession, LiveVerifier
from detection_rules import validate_rule
from task_harness import plan_request

ROOT = Path(__file__).resolve().parent
NORMAL_FRAME_QUEUE = 6
AGENT_FRAME_QUEUE = 24


class ScheduledClip:
    def __init__(self, backend, compute):
        self.raw = backend
        self.backend = backend.backend
        self.lock = compute
        self.cameras_waiting = deque()
        self.order = threading.Condition()
        self._warm_stop = threading.Event()
        self._warm_thread = None
        self._warm_error = None

    def enable_warmup(self):
        if os.environ.get("EA_VLM_KEEP_WARM") == "1" and self._warm_thread is None:
            self._warm_thread = threading.Thread(target=self._warm_encoders, name="clip-warmup", daemon=True)
            self._warm_thread.start()

    def warmup_status(self):
        flags = self.raw.encoder_readiness()
        enabled = self._warm_thread is not None
        if not enabled:
            state = "disabled"
        elif all(flags.values()):
            state = "ready"
        else:
            state = "retrying" if self._warm_error else "warming"
        return dict(enabled=enabled, state=state, error=self._warm_error if state == "retrying" else None, **flags)

    def _warm_encoders(self):
        from PIL import Image

        retry = 1.0
        while not self._warm_stop.is_set():
            error = None
            for channel in ("text", "image"):
                if self._warm_stop.is_set():
                    return
                # Between encoders give real searches and cameras a chance to take the device.
                with self.lock.background("strict") as granted:
                    if not granted or self.raw.encoder_readiness()[channel + "_ready"]:
                        continue
                    try:
                        if channel == "text":
                            self.text(PROMPTS["person"])
                        else:
                            shm = "/dev/shm" if os.access("/dev/shm", os.W_OK | os.X_OK) else None
                            with tempfile.NamedTemporaryFile(suffix=".jpg", dir=shm) as neutral:
                                Image.new("RGB", (224, 224), (114, 114, 114)).save(neutral, format="JPEG")
                                neutral.flush()
                                self.raw.image(neutral.name)
                    except Exception as exc:
                        error = f"{channel}: {type(exc).__name__}"
            self._warm_error = error
            if all(self.raw.encoder_readiness().values()):
                return
            self._warm_stop.wait(retry if error else 0.1)
            retry = min(30.0, 2 * retry) if error else 1.0

    def stop_warmup(self):
        self._warm_stop.set()
        if self._warm_thread is not None:
            self._warm_thread.join(timeout=2.0)

    @contextmanager
    def camera_turn(self):
        # Each capture has one inference worker and therefore at most one ticket.
        ticket = object()
        with self.order:
            self.cameras_waiting.append(ticket)
            self.order.wait_for(lambda: self.cameras_waiting[0] is ticket)
        try:
            with self.lock.camera():
                yield
        finally:
            with self.order:
                self.cameras_waiting.popleft()
                self.order.notify_all()

    @lru_cache(maxsize=128)
    def text(self, text):
        with self.lock:
            return self.raw.text(text)

    def image(self, image):
        with self.lock:
            return self.raw.image(image)


class AnalysisClip:
    """Share encoders while keeping non-interactive crops out of the search queue."""
    def __init__(self, shared):
        self.shared = shared
        self.backend = shared.backend

    def image(self, image):
        with self.shared.camera_turn():
            return self.shared.raw.image(image)

    def text(self, text):
        with self.shared.lock.camera():
            return self.shared.text(text)


class SessionStop(threading.Event):
    """Closing a failed capture cancels this session while allowing the camera to reconnect."""

    def __init__(self, camera_stop):
        super().__init__()
        self.camera_stop = camera_stop

    def is_set(self):
        return super().is_set() or self.camera_stop.is_set()


class AnalysisChanged(Exception):
    """The camera detector was disabled while waiting for its model slot."""


class CameraClip:
    """Pace each camera at the actual image-encoder entry, including after a query stall."""

    def __init__(self, shared, feed):
        self.shared = shared
        self.feed = feed
        self.generation = -1
        self.last_image = -float("inf")

    def check(self):
        if not self.feed.recognizes(self.generation):
            raise AnalysisChanged

    def text(self, text):
        with self.shared.lock.camera():
            self.check()
            return self.shared.text(text)

    def _paced(self, encode, image):
        delay = self.last_image + self.feed.interval - time.monotonic()
        if delay > 0:
            self.feed.stop.wait(delay)
        with self.shared.camera_turn():
            self.check()
            self.last_image = time.monotonic()
            self.feed.image_count += 1
            return encode(image)

    def image(self, path):
        return self._paced(self.shared.raw.image, path)

    def image_bytes(self, jpeg):
        return self._paced(lambda data: image_vector(self.shared.raw, data), jpeg)


class Feed:
    def __init__(self, camera):
        self.camera = camera
        self.stop = threading.Event()
        self.thread = None
        self.live = LivePreview()
        self.transport = ""
        self.jpeg = None
        self.stamp = 0.0
        self.preview_count = 0
        self.frames = 0
        self.image_count = 0
        self.interval = 1
        self.events = 0
        self.drops = 0
        self.backlog = 0
        self.peak_backlog = 0
        self.catching_up = False
        self.skipped = 0
        self.recent_drop_at = 0.0
        self.generation = 0
        self.generation_since = time.monotonic()
        self.alert_generation = 0
        self.alert_since = self.generation_since
        self.status = "starting"
        self.error = ""
        self.rule_execution = None

    def reset_analysis(self):
        self.generation += 1
        self.generation_since = time.monotonic()

    def recognizes(self, generation):
        return (
            generation == self.generation
            and self.camera["detection_enabled"]
            and not self.stop.is_set()
        )

    def reset_alert(self):
        self.alert_generation += 1
        self.alert_since = time.monotonic()
        self.rule_execution = None

    def accepts_alert(self, alert):
        return bool(
            self.camera["task"]
            and alert.get("generation") == self.alert_generation
        )


class Workbench:
    def __init__(self, data, private=None):
        self.data = Path(data).resolve()
        self.data.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.media = self.data / "media"
        self.registry = Registry(Path(private or ROOT / "private"))
        self.compute = ForegroundCompute()
        self.language_busy = threading.Event()
        self.lock = threading.RLock()
        self.clip = ScheduledClip(ClipBackend(), self.compute)
        self.analysis_clip = AnalysisClip(self.clip)
        self.language = InternVLAgent(self.data)
        self.store = EventStore(self.data, self.clip)
        self.feeds = {}
        self.log = ActivityLog(self.data)
        if not self.log.recent(kind="event", limit=1):
            for event in reversed(self.store.list_events(limit=200)):
                self.log.record(
                    "event",
                    event["camera_id"],
                    "已核对历史事件索引",
                    event_id=event["id"],
                    event_time=event["time"],
                )
        self.task_lock = threading.RLock()
        self.agent_runtime = AgentRuntime(self.compute, self._review_pressure)
        self.structured = StructuredIndexService(self.store, self.analysis_clip, self.agent_runtime,
                                                self.log, search_clip=self.clip)
        self._deep_boxes = OrderedDict()
        self.ranker = SearchRanking(self.store, self.agent_runtime, self.log,
                                    evidence_provider=self._deep_subjects, memo=self.structured.vlm_memo)
        self.rule_verifier = LiveVerifier(self.agent_runtime, self.log)
        if self.clip.backend == "ea6530-npu":
            EventMedia.cleanup_stale()
        self.clip.enable_warmup()
        self.agent_runtime.prepare_before_capture()
        for row in self.registry.all():
            if row["enabled"]:
                self._launch(row)
        self.agent_runtime.enable_residency()

    def _review_pressure(self):
        now=time.monotonic()
        with self.lock:
            # Finalizing a short GOP normally releases 2–4 samples together.
            # A bounded burst is not sustained overload: only a full queue,
            # catch-up mode or actual recent frame loss should stop model work.
            return any((f.catching_up or f.backlog >= NORMAL_FRAME_QUEUE
                        or now-getattr(f,'recent_drop_at',0)<2) and not f.stop.is_set()
                       for f in self.feeds.values())

    def _launch(self, row):
        with self.lock:
            old = self.feeds.get(row["id"])
            if old and old.thread.is_alive() and not old.stop.is_set():
                return old
            feed = Feed(dict(row))
            feed.clip = CameraClip(self.clip, feed)
            self.feeds[row["id"]] = feed
            feed.thread = threading.Thread(target=self._run, args=(feed,), daemon=True)
            feed.thread.start()
            return feed

    def _run(self, feed):
        while not feed.stop.is_set():
            try:
                with self.lock:
                    feed.status = "reconnecting" if feed.error else "starting"
                self._session(feed)
                if feed.stop.is_set():
                    break
                raise RuntimeError("视频流已结束")
            except Exception as exc:
                if feed.stop.is_set():
                    break
                # Capture subprocess errors may contain the protected source address.
                safe = str(exc).replace(
                    str(feed.camera.get("url") or "<<none>>"), "[视频源]"
                )
                if "rtsp://" in safe.lower() or "rtsps://" in safe.lower():
                    safe = "视频源读取失败"
                with self.lock:
                    feed.error = safe[:200]
                    feed.status = "reconnecting"
                    feed.jpeg = None
                report_failure(feed.camera["url"], feed.transport)
                self.log.record(
                    "camera", feed.camera["id"], "连接中断，自动重连", error=safe[:200]
                )
                if feed.stop.wait(2):
                    return
        with self.lock:
            feed.status = "stopped"

    def _session(self, feed):
        info = feed.camera
        ram = EventMedia()
        session_stop = SessionStop(feed.stop)
        dimensions = json.loads(info.get("metadata") or "{}")

        def preview(jpeg, stamp):
            with self.lock:
                if feed.stop.is_set():
                    return
                first = feed.status != "online"
                feed.jpeg = jpeg
                feed.stamp = time.time()
                feed.preview_count += 1
                feed.status = "online"
                feed.error = ""
            if first:
                if feed.transport != info.get("transport") and dimensions.get("codec"):
                    dimensions["transport"] = feed.transport
                    self.registry.remember_stream(info["id"], info["url"], dimensions)
                    info.update(
                        transport=feed.transport, metadata=json.dumps(dimensions)
                    )
                self.log.record(
                    "camera", info["id"], "已收到摄像头画面", protocol=feed.transport
                )

        def dropped(item):
            feed.skipped += 1
            feed.recent_drop_at=time.monotonic()
            self.log.record(
                "frame",
                info["id"],
                "分析队列已满，跳过较早的抽帧",
                offset=round(item["offset"], 2),
            )

        def backlog(depth):
            with self.lock:
                feed.backlog = depth
                feed.peak_backlog = max(depth, feed.peak_backlog)
                if depth > NORMAL_FRAME_QUEUE:
                    feed.catching_up = True
                elif depth <= 2:
                    feed.catching_up = False

        def analysis_window():
            with self.lock:
                generation = feed.generation if info["detection_enabled"] else None
                return generation, feed.generation_since

        decoder = info.get("codec", "h264")
        if self.clip.backend == "ea6530-npu":
            decoder += "_" + "taco"
        frames = None
        try:
            # Camera encoders can change resolution/codec while retaining the
            # same URL. A fresh connection must refresh hardware-scaler input
            # dimensions, rather than retaining an indefinitely cached format.
            try:
                dimensions = dict(probe(info["url"], "auto"), automatic=True)
                self.registry.remember_stream(info["id"], info["url"], dimensions)
                info.update(transport=dimensions["transport"],codec=dimensions["codec"],metadata=json.dumps(dimensions))
                decoder=dimensions['codec']+('_taco'if self.clip.backend=='ea6530-npu'else'')
            except ValueError:
                pass  # Keep the previous verified format if discovery is temporarily unavailable.
            if feed.stop.is_set():
                return
            feed.transport = choose_transport(
                info["url"], info.get("transport", "auto")
            )
            source = iter_frames(
                info["url"],
                self.media,
                camera_id=info["id"],
                stop_event=session_stop,
                decoder=decoder,
                rtsp_transport=feed.transport,
                live_preview=feed.live,
                source_width=dimensions.get("width"),
                source_height=dimensions.get("height"),
                decoder_scale_width=960,
                ffmpeg=os.getenv("DEMO_FFMPEG"),
                media_store=ram,
                on_preview=preview,
                analysis_window=analysis_window,
            )
            frames = buffered_live_frames(
                source, session_stop, backlog, limit=NORMAL_FRAME_QUEUE, on_drop=dropped,
                burst_limit=AGENT_FRAME_QUEUE,
                burst_active=lambda: self.language_busy.is_set() or feed.catching_up,
            )
            indexer = None
            rule_session = None
            rule_signature = None
            generation = -1
            last = None
            try:
                for item in frames:
                    if feed.stop.is_set():
                        break
                    with self.lock:
                        if not feed.recognizes(item["analysis_generation"]):
                            continue
                        if generation != feed.generation:
                            indexer = None
                            rule_session = None
                            rule_signature = None
                            generation = feed.generation
                        feed.frames += 1
                        drops=item.get('capture_drops',0)
                        if drops>feed.drops:feed.recent_drop_at=time.monotonic()
                        feed.drops = drops
                        feed.interval = self._analysis_interval()
                        # Motion still sees every source sample so a brief change
                        # after a quiet interval may immediately claim an image slot.
                        item["image_interval_seconds"] = feed.interval * (2 if feed.catching_up else 1)
                        item["task_interval_seconds"] = feed.interval
                        alert_generation = feed.alert_generation
                        received = item["received_monotonic"]
                        alert_enabled = bool(
                            info["task"] and received is not None and received >= feed.alert_since
                        )
                        task_plan = json.loads(info.get("task_plan") or "null")
                    last = item
                    feed.clip.generation = generation
                    started = time.monotonic()
                    previous_images = feed.image_count
                    try:
                        if indexer is None:
                            indexer = MotionIndexer(feed.clip)
                        executable = bool(alert_enabled and task_plan and task_plan.get('version') == 2)
                        result = indexer.observe(
                            item["jpeg"], item,
                            alert_enabled=alert_enabled and not executable, alert_generation=alert_generation,
                            task_plan=task_plan if not executable else None,
                        )
                        if executable:
                            signature = (alert_generation, json.dumps(task_plan,sort_keys=True))
                            if rule_session is None or signature != rule_signature:
                                def alive(g=generation, ag=alert_generation):
                                    return feed.recognizes(g) and feed.alert_generation==ag and bool(feed.camera['task'])
                                rule_session=LiveRuleSession(task_plan,self.structured,self.analysis_clip,self.rule_verifier,
                                    camera=info['id'],generation=alert_generation,alive=alive,
                                    checkpoint=self.registry.rule_checkpoint(info['id'],task_plan),
                                    save_checkpoint=lambda state,cid=info['id'],p=task_plan:self.registry.rule_checkpoint(cid,p,state))
                                rule_signature=signature
                            try:
                                for event in rule_session.observe(item['jpeg'],item):
                                    result['extra_events'].append(event)
                                feed.rule_execution=rule_session.status()
                            except (OSError,RuntimeError,ValueError) as exc:
                                rule_session.state.reset_continuity()
                                feed.rule_execution={**rule_session.status(),'state':'uncertain',
                                                     'error':'当前画面暂无法判断，正在重试'}
                                self.log.record('rule',info['id'],'任务观察暂缓',error=type(exc).__name__)
                        else:
                            rule_session=None;rule_signature=None;feed.rule_execution=None
                    except AnalysisChanged:
                        continue
                    scores = result.get("scores") or {}
                    with self.task_lock:
                        if not feed.recognizes(generation):
                            continue
                        encoded = feed.image_count > previous_images
                        if alert_generation != feed.alert_generation:
                            scores = {k: scores[k] for k in ("source", "motion") if k in scores}
                        if "positive" in scores:
                            action = "CLIP 画面对比"
                        elif encoded:
                            action = "运动关键帧 CLIP 编码"
                        else:
                            action = "移动侦测"
                        self.log.record(
                            "frame", info["id"], action,
                            offset=round(item["offset"], 2),
                            motion=round(item.get("motion", 0), 5),
                            status=result["status"],
                            scores=scores,
                            ms=round((time.monotonic() - started) * 1000, 1),
                        )
                    saved = self._save_result(result, item, ram, feed, generation)
                    if saved and rule_session is not None:
                        with self.task_lock:
                            rule_session.persist_checkpoint()
            finally:
                # A source disconnect may end a short motion interval. The last frame
                # retains its recording lease until the sealed evidence is saved.
                if indexer is not None and last is not None and feed.recognizes(generation):
                    self._save_result(indexer.flush(), last, ram, feed, generation)
        finally:
            if frames is not None:
                frames.close()
            ram.close()

    def _analysis_interval(self):
        # Board tests sustained four simultaneous 1 Hz image encoders with
        # headroom for interactive search. Eight moving cameras share that budget.
        enabled = sum(
            bool(feed.camera["detection_enabled"]) and not feed.stop.is_set()
            for feed in self.feeds.values()
        )
        return 1 if enabled <= 4 else 2

    def _save_result(self, result, item, ram, feed, generation):
        events = ([result["event"]] if result.get("event") else []) + result.get("extra_events", [])
        for event in events:
            try:
                self._persist(event, item, ram, feed, generation)
            except MediaStorageError as exc:
                self.log.record("event", feed.camera["id"], "事件未保存", error=exc.strerror)
                return False
        alert = result.get("alert")
        if alert:
            with self.task_lock:
                if feed.recognizes(generation) and feed.accepts_alert(alert):
                    linked = self.store.attach_alert(feed.camera["id"], alert)
                    if linked:
                        self.log.record(
                            "event", feed.camera["id"], "检测任务告警已关联运动事件",
                            event_id=linked["event_id"], alert_id=linked["alert_id"],
                        )
        return True

    def _persist(self, event, item, ram, feed, generation):
        with self.lock:
            if not feed.recognizes(generation):
                return
        event["camera_name"] = feed.camera["name"]
        event["source_kind"] = "rtsp"
        clip = ram.event_clip(event, item)
        if not clip:
            raise RuntimeError("事件短片未能封存")
        with self.task_lock:
            if not feed.recognizes(generation):
                return
            event["alerts"] = [a for a in event.get("alerts", []) if feed.accepts_alert(a)]
            if event.get("event_type") == "semantic" and not event["alerts"]:
                return
            eid = self.store.save_event(feed.camera["id"], event, clip)
            feed.events += 1
        self.structured.enqueue_event(eid)
        for index, frame in enumerate(
            sorted(event["evidence"], key=lambda v: v["offset"]), start=1
        ):
            self.log.record(
                "event",
                feed.camera["id"],
                "证据图及特征已入库",
                event_id=eid,
                evidence_frame=index,
                offset=round(frame["offset"], 3),
                dimensions=512,
                source=frame["scores"].get("source"),
                positive=frame["scores"].get("positive"),
            )
        self.log.record(
            "event",
            feed.camera["id"],
            "事件、证据帧与向量已入库",
            event_id=eid,
            frames=len(event.get("evidence", [])),
            state=event["state"],
        )

    def add_camera(self, b, *, verified_onvif=None, verified_stream=None):
        transport = "auto"
        meta = dict(verified_stream or probe(b.get("url"), transport), automatic=True)
        if verified_onvif:
            meta["onvif"] = verified_onvif
        with self.lock:
            if verified_onvif:
                registered = self.registry.identify_registered(b["url"], verified_onvif)
                if registered:
                    return dict(registered, camera_id=registered["id"], probe=meta,
                                already_added=True, reply="摄像头已接入，已更新设备型号。")
            cid = self.registry.add(
                b.get("name"), b.get("url"), meta.get("transport", transport), meta
            )
            row = self.registry.get(cid)
            old = self.feeds.get(cid)
            changed = bool(
                old
                and any(
                    old.camera.get(k) != row[k] for k in ("url", "transport", "codec")
                )
            )
            if old and not changed:
                old.camera["name"] = row["name"]
            if changed:
                old.stop.set()
            self._launch(row)
        self.log.record(
            "camera", cid, "摄像头已接入", protocol=meta["transport"]
        )
        return {
            "id": cid,
            "camera_id": cid,
            "name": row["name"],
            "probe": meta,
            "reply": "摄像头已接入",
        }

    def delete_camera(self, cid):
        if not isinstance(cid, str) or not cid:
            raise ValueError("请选择要删除的摄像头")
        with self.task_lock, self.lock:
            name = self.registry.remove(cid)
            worker = self.feeds.pop(cid, None)
            if worker:
                worker.stop.set()
                worker.reset_analysis()
                worker.camera["task"] = None
        if name is not None:
            self.log.record("camera", cid, "已删除摄像头", camera_name=name)
        return {"camera_id": cid, "removed": name is not None, "reply": "摄像头已删除"}

    def enable_camera(self, cid, enabled):
        with self.lock:
            self.registry.enable(cid, enabled)
            if enabled:
                self._launch(self.registry.get(cid))
            else:
                worker = self.feeds.get(cid)
                if worker:
                    worker.stop.set()
        self.log.record(
            "camera", cid, "监看已启用" if enabled else "监看已暂停"
        )
        return {"camera_id": cid, "active": enabled}

    def set_detection(self, cid, active):
        if not isinstance(cid, str) or not cid or not isinstance(active, bool):
            raise ValueError("请选择摄像头和有效的事件检测开关")
        with self.task_lock, self.lock:
            self.registry.set_detection(cid, active)
            feed = self.feeds.get(cid)
            if feed and bool(feed.camera["detection_enabled"]) != active:
                feed.camera["detection_enabled"] = int(active)
                feed.reset_analysis()
            self.log.record("camera", cid, "事件检测已开启" if active else "事件检测已关闭")
        return {"camera_id": cid, "active": active, "detection_enabled": active}

    def _intent(self, text):
        return plan_request(text,self._model_intent,strict_model=os.getenv('EA_TASK_MODEL_STRICT')=='1')

    def _model_intent(self, text):
        with self.agent_runtime.foreground_model() as runner:
            self.language_busy.set()
            try:
                return self.language.task_intent(
                    text, runner=runner, cancelled=self.agent_runtime.foreground_cancelled,structured_rules=True
                )
            finally:
                self.language_busy.clear()

    def task(self, b):
        rows = self.registry.all()
        existing_tasks = [
            {"id": row["id"], "camera_id": row["id"], "scenario": SCENARIO, "active": bool(row["task"])}
            for row in rows if row["task"] is not None
        ]
        decision = interpret_task(
            str(b.get("text") or ""),
            b.get("camera_id"),
            rows,
            self._intent,
            existing_tasks=existing_tasks,
            max_active=MAX_ACTIVE_TASKS,
        )
        if decision.get("accepted"):
            if decision['plan'].get('version')==2 and b.get('zone') is not None:
                decision['plan']=validate_rule({**decision['plan'],'zone':b['zone']})
                decision['interpretation']['plan']=decision['plan']
            compiled = time.monotonic()
            try:
                if decision['plan'].get('version')==1:
                    for key in ("condition", "negative_condition"):
                        self.clip.text(decision["plan"][key])
            except (OSError, RuntimeError, ValueError) as exc:
                decision["accepted"] = False
                decision["interpretation"].update(reason="clip_prompt_failed", decision="reject", error=str(exc)[:160])
                decision["reply"] = "模型已解析任务，但视觉条件编码尚未完成，请稍后重试。"
            decision["interpretation"]["clip_compile_ms"] = round(1000 * (time.monotonic() - compiled), 2)
        if decision.get("accepted"):
            cid = decision["camera_id"]
            with self.task_lock:
                existing = self.registry.get(cid)["task"] is not None
                if existing:
                    decision["accepted"] = False
                    decision["interpretation"].update(reason="already_exists", decision="reject")
                    decision["reply"] = "该摄像头已部署检测任务，请先删除旧任务后创建。"
                elif sum(bool(row["task"]) for row in self.registry.all()) >= MAX_ACTIVE_TASKS:
                    # A concurrent creation or resume may have filled the last slot.
                    decision["accepted"] = False
                    decision["interpretation"].update(reason="capacity_full", decision="reject")
                    decision["reply"] = f"已启用 {MAX_ACTIVE_TASKS} 个检测任务。请先暂停一项，再创建新任务。"
                else:
                    self._toggle_task(cid, True, str(b.get("text") or ""), plan=decision["plan"])
                    label = decision["plan"]["condition"]
                    if decision['plan'].get('version')==2 and self.registry.get(cid)["detection_enabled"]:
                        decision['reply']='任务已保存，收到下一次画面后开始检测。'
                    elif self.registry.get(cid)["detection_enabled"]:
                        decision["reply"] = f"已创建检测任务，出现“{label}”时提醒。"
                    else:
                        decision["reply"] = f"已创建“{label}”检测任务，开启该摄像头的事件检测后开始识别。"
            if existing or decision["accepted"]:
                decision["task"] = next((t for t in self.tasks() if t["camera_id"] == cid), None)
        self.log.record(
            "task",
            b.get("camera_id"),
            decision.get("reply", "创建任务"),
            accepted=decision.get("accepted", False),
            model=decision["interpretation"].get("model"),
            mode=decision["interpretation"].get("mode"),
            tool=decision["interpretation"].get("proposed_tool"),
            instruction=str(b.get("text") or "")[:300],
            executed=decision["interpretation"].get("executed", False),
            cache_hit=decision["interpretation"].get("cache_hit", False),
            outputs=decision["interpretation"].get("outputs", []),
            inference_ms=decision["interpretation"].get("inference_ms"),
            native_pid=decision["interpretation"].get("native_pid"),
            model_calls=decision["interpretation"].get("model_calls"),
            stages=decision["interpretation"].get("stages", []),
            clip_compile_ms=decision["interpretation"].get("clip_compile_ms"),
            plan=decision.get("plan"),
            reason=decision["interpretation"].get("reason"),
            restriction=decision["interpretation"].get("restriction"),
            routing_source=decision['interpretation'].get('routing_source'),
            model_proposed_tool=decision['interpretation'].get('model_proposed_tool'),
            decision_basis=decision['interpretation'].get('decision_basis'),
        )
        return decision

    def _toggle_task(self, cid, active, instruction=None, plan=None):
        with self.task_lock, self.lock:
            self.registry.set_task(cid, active, instruction, limit=MAX_ACTIVE_TASKS, plan=plan)
            row = self.registry.get(cid)
            f = self.feeds.get(cid)
            if f:
                if bool(f.camera["task"]) != active or f.camera.get("task_plan") != row["task_plan"]:
                    f.reset_alert()
                f.camera["task"] = int(active)
                f.camera["task_plan"] = row["task_plan"]
            if active and (not f or f.stop.is_set() or not f.thread.is_alive()):
                self.enable_camera(cid, True)

    def toggle_task(self, cid, active):
        self._toggle_task(cid, active)
        self.log.record("task", cid, "任务已开启" if active else "任务已暂停")
        return {
            "camera_id": cid,
            "active": active,
            "reply": "任务已开启" if active else "任务已暂停",
        }

    def delete_task(self, cid):
        with self.task_lock, self.lock:
            self.registry.delete_task(cid)
            feed = self.feeds.get(cid)
            if feed:
                feed.reset_alert()
                feed.camera["task"] = None
                feed.camera["task_plan"] = None
        self.log.record("task", cid, "已删除检测任务")
        return {"camera_id": cid, "reply": "已删除任务"}

    def _deep_subjects(self, raw, image, event_id):
        """Use exact-frame cached boxes or the existing NPU detector, never a second model."""
        from structured_engine.person_features import filter_person_boxes
        key=hashlib.sha256(raw).hexdigest()
        if key in self._deep_boxes:
            self._deep_boxes.move_to_end(key)
            return self._deep_boxes[key]
        with self.structured.lock:
            rec=self.structured.records.get(event_id)
            if rec and image==f"/media/events/{rec['folder']}/{rec['best_file']}" and rec.get('persons') and len(rec['persons'])<6:
                result={'persons':[{'bbox':p['bbox'],'score':p['det_score']}for p in rec['persons']],
                        'detector_executed':False,'exact_frame_cache':True}
                self._deep_boxes[key]=result
                while len(self._deep_boxes)>128:self._deep_boxes.popitem(last=False)
                return result
        if self.compute.demanded(self.agent_runtime.mode) or self.agent_runtime.agent_queue or self.agent_runtime._pressure()[0]:
            return None
        detector=self.structured.yolo
        if detector is None:return {'persons':[],'detector_executed':False}
        with self.compute.background(self.agent_runtime.mode)as granted:
            if not granted:return None
            dets,width,height=detector.detect(raw,conf_thresh=.22,commercial_only=True)
        people=filter_person_boxes(dets,width,height,min_conf=.28,min_rel_area=.001,max_persons=max(1,len(dets)))
        result={'persons':people,'detector_executed':True,'width':width,'height':height}
        self._deep_boxes[key]=result
        while len(self._deep_boxes)>128:self._deep_boxes.popitem(last=False)
        return result

    def deep_search(self, jid, after):
        source = self.ranker.deep_context(jid, after)
        if 'existing' in source:return source['existing']
        # Full filtered CLIP recall: never accepted_only structured attributes.
        # Camera/time boundaries stay hard, including timestamps of alternate frames.
        from deep_query import compile_intent,recall_queries
        from deep_scope import resolve_scope
        visual,scope=resolve_scope(source['text'],source['scope'],self.registry.all())
        intent=compile_intent(source['text'],visual=visual)
        if intent.final_check and hasattr(self,'agent_runtime'):
            from search_match import prepare_deep_query
            from vlm_runtime.contract import requested_tokens
            try:requested_tokens(prepare_deep_query(intent.visual).prompt.replace('图中有','框内此人符合',1) if intent.person else prepare_deep_query(intent.visual).prompt,self.agent_runtime.runner.model_dir)
            except ValueError as exc:
                raise ValueError('描述较长，请保留目标、外观和动作等关键条件，或分成两次查询；快速结果已保留。')from exc
        queries=recall_queries(intent)
        recall=self.store.search_candidates(text=queries[0],include_alternates=True,**scope)
        scores={row['id']:1/(60+n+1)for n,row in enumerate(recall['hits'])}
        for query in queries[1:]:
            stream=self.store.search_candidates(text=query,include_alternates=False,**scope)
            for n,row in enumerate(stream['hits']):scores[row['id']]=scores.get(row['id'],0)+.7/(60+n+1)
        recall['hits'].sort(key=lambda row:-scores[row['id']])
        return self.ranker.deep(jid, after, recall['hits'], source['revision'],intent=intent,scope=scope)

    def search(self, **kwargs):
        started = time.monotonic()
        if kwargs.get("image") is not None or str(kwargs.get("text", "")).strip():
            kwargs.pop("limit", None)
            kwargs.pop("initial_count", None)
            structured_res = None
            if kwargs.get("image") is None and str(kwargs.get("text", "")).strip():
                try:
                    structured_res = self.structured.search_structured(
                        kwargs.get("text", ""),
                        camera_id=kwargs.get("camera_id", ""),
                        start_ts=kwargs.get("start_ts"),
                        end_ts=kwargs.get("end_ts"),
                        event_type=kwargs.get("event_type"),
                    )
                except Exception:
                    logging.getLogger(__name__).warning("结构化混合检索异常，回退向量初选", exc_info=True)
                    structured_res = None
            if structured_res is not None:
                ranking = self.ranker.register_candidates(
                    structured_res["candidate_rows"], source_count=structured_res["candidates"],
                    method="structured_hybrid", text=kwargs.get('text',''), scope=structured_res['filters']
                )
                result = dict(
                    hits=ranking["hits"],
                    candidates=structured_res["candidates"],
                    query=structured_res["query"],
                    filters=structured_res["filters"],
                    metric="structured_hybrid",
                    attributes=structured_res["attributes"],
                    parsed=structured_res["parsed"],
                    recall={"method": "structured_hybrid", "latency_ms": structured_res["latency_ms"]},
                    ranking=ranking,
                )
            else:
                result = self.store.search_candidates(**kwargs)
                candidates = result.pop("hits")
                try:
                    # Query-time VLM filtering reduced image-search quality and blocked
                    # open queries for minutes. Reuse indexed facts and visual embeddings.
                    # Background enrichment remains responsible for reusable understanding.
                    ranking = self.ranker.register_candidates(
                        candidates, method="clip_similarity", source_count=len(candidates),
                        text=kwargs.get('text','') if kwargs.get('image') is None else '',
                        scope=result.get('filters',{}))
                except Exception:
                    logging.getLogger(__name__).exception(
                        "模型筛选未能启动，返回本批向量初选"
                    )
                    preview = self.store.ranking_hits(candidates[:INITIAL_BATCH_SIZE])
                    ranking = dict(
                        id=None,
                        state="unavailable",
                        percent=0,
                        hits=preview,
                        candidate_count=len(candidates),
                        batch_start=1 if preview else 0,
                        batch_end=min(INITIAL_BATCH_SIZE, len(candidates)),
                        method="clip_preview",
                        order=[h["id"] for h in preview],
                        screened_count=0,
                        accepted_count=0,
                        batch_added=0,
                        has_more=False,
                        retryable=False,
                        reason="模型筛选暂不可用，当前显示本批向量初选。",
                    )
                result["hits"] = ranking["hits"]
                result["recall"] = result.pop("ranking")
                result["ranking"] = ranking
        else:
            kwargs.setdefault("limit", 96)
            result = self.store.search(**kwargs)
        self.log.record(
            "query",
            kwargs.get("camera_id"),
            "以图搜事件"
            if kwargs.get("image")
            else "以文搜事件"
            if kwargs.get("text")
            else "筛选事件",
            text=result.get("query", "")[:200],
            candidates=result["candidates"],
            hits=len(result["hits"]),
            matches=[
                {
                    "event_id": h["id"],
                    "similarity": round(h["score"], 4)
                    if h.get("score") is not None
                    else None,
                    "offset": h.get("matched_offset"),
                    "region": h.get("match_region"),
                }
                for h in result["hits"]
            ],
            ms=round((time.monotonic() - started) * 1000, 1),
        )
        return result

    def cameras(self):
        out = []
        with self.lock:
            for row in self.registry.all():
                cid = row["id"]
                feed = self.feeds.get(cid)
                fresh = bool(
                    feed
                    and feed.jpeg
                    and time.time() - feed.stamp < 5
                    and not feed.stop.is_set()
                )
                status = (
                    "stopped"
                    if not row["enabled"]
                    else (
                        "online"
                        if fresh
                        else (
                            feed.status
                            if feed and feed.status != "online"
                            else "connecting"
                        )
                    )
                )
                out.append(
                    {
                        "id": cid,
                        "name": row["name"],
                        "active": bool(row["enabled"]),
                        "status": status,
                        "preview_url": f"/api/camera/{cid}/preview.jpg",
                        "detection_enabled": bool(row["detection_enabled"]),
                        "motion_enabled": bool(row["enabled"] and row["detection_enabled"]),
                        "last_frame_at": feed.stamp if feed else 0,
                        "preview_count": feed.preview_count if feed else 0,
                        "sampled_frames": feed.frames if feed else 0,
                        "analysis_interval_seconds": self._analysis_interval(),
                        "clip_image_count": feed.image_count if feed else 0,
                        "capture_drops": feed.drops + feed.skipped if feed else 0,
                        "backlog": feed.backlog if feed else 0,
                        "peak_backlog": feed.peak_backlog if feed else 0,
                        "error": feed.error if feed and row["enabled"] else "",
                        "codec": row["codec"],
                        "transport": feed.transport if feed else "",
                        "metadata": json.loads(row["metadata"]),
                    }
                )
        return out

    def tasks(self):
        with self.lock:
            cams = {c["id"]: c for c in self.cameras()}
            rows = self.registry.all()
        result = []
        for r in rows:
            if r["task"] is None:
                continue
            plan = json.loads(r.get("task_plan") or "null")
            feed=self.feeds.get(r['id'])
            execution=getattr(feed,'rule_execution',None) if feed else None
            result.append({
                "id": r["id"],
                "camera_id": r["id"],
                "camera_name": r["name"],
                "scenario": SCENARIO if plan else "parcel_delivery_clue",
                "scenario_name": plan["condition"] if plan else "人拿箱子 · 送件线索",
                "plan": plan,
                "execution": execution,
                "active": bool(r["task"]),
                "detection_enabled": bool(r["detection_enabled"]),
                "status": (
                    "paused"
                    if not r["task"]
                    else "starting" if plan and plan.get('version')==2 and not (execution or {}).get('loaded')
                    and r["detection_enabled"] and cams[r["id"]]["status"] == "online"
                    else "running"
                    if r["detection_enabled"] and cams[r["id"]]["status"] == "online"
                    else "waiting"
                ),
                "instruction": r["instruction"],
            })
        return result

    def status(self):
        with self.lock:
            cameras = self.cameras()
            tasks = self.tasks()
        clip_model = getattr(getattr(self.clip, "raw", self.clip), "model_id", None)
        return {
            "backend": self.clip.backend,
            "clip_model": clip_model if isinstance(clip_model, str) else None,
            "clip_warmup": self.clip.warmup_status(),
            "visual_warmup": self.agent_runtime.residency_status(),
            "structured_index": self.structured.status(),
            "language": self.language.status(),
            "capacity": {"cameras": MAX_CAMERAS, "tasks": MAX_ACTIVE_TASKS},
            "cameras": cameras,
            "tasks": tasks,
            "events": self.store.list_events(),
            "latest_alert_id": next(
                (a["alert_id"] for a in self.store.list_alerts(limit=1)), 0
            ),
        }

    def live_streams(self):
        with self.lock:
            return {
                cid: f.live.manifest()
                for cid, f in self.feeds.items()
                if not f.stop.is_set()
            }

    def live_segment(self, cid, epoch, seq):
        with self.lock:
            f = self.feeds.get(cid)
            if not f or f.stop.is_set():
                raise FileNotFoundError
            data = f.live.init(epoch) if seq is None else f.live.fragment(epoch, seq)
            if not data:
                raise FileNotFoundError
            return data

    def preview(self, cid):
        with self.lock:
            feed = self.feeds.get(cid)
            if (
                not feed
                or feed.stop.is_set()
                or not feed.jpeg
                or time.time() - feed.stamp > 8
            ):
                raise FileNotFoundError
            return feed.jpeg

    def close(self):
        with self.lock:
            feeds = list(self.feeds.values())
            for f in feeds:
                f.stop.set()
        for f in feeds:
            f.thread.join(4)
        self.rule_verifier.close()
        self.structured.close()
        self.clip.stop_warmup()
        self.ranker.close()
        self.agent_runtime.close()
