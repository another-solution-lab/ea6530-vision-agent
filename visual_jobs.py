"""Single resident InternVL engine for task instructions and its startup probe."""

import logging
import os
import re
import threading
import time
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

LOG = logging.getLogger(__name__)


class ForegroundCompute:
    """RLock-compatible foreground admission. Workers can yield without changing capture order."""

    def __init__(self):
        self.lock = threading.RLock()
        self.guard = threading.Lock()
        self.changed = threading.Condition(self.guard)
        self.local = threading.local()
        self.count = self.interactive = 0

    def _start(self, interactive):
        with self.changed:
            self.count += 1
            self.interactive += int(interactive)
            # Existing inference finishes normally; newly arriving analysis
            # waits for queued customer requests. Nested owner calls must not
            # wait on a request that itself needs the lock held by this thread.
            if not interactive and not getattr(self.local, 'depth', 0):
                self.changed.wait_for(lambda: not self.interactive)
        self.lock.acquire()
        self.local.depth = getattr(self.local, 'depth', 0) + 1

    def _end(self, interactive):
        self.lock.release()
        self.local.depth -= 1
        with self.changed:
            self.count -= 1
            self.interactive -= int(interactive)
            self.changed.notify_all()

    def __enter__(self):
        self._start(True)
        return self

    def __exit__(self, *args):
        self._end(True)

    @contextmanager
    def camera(self):
        self._start(False)
        try:
            yield
        finally:
            self._end(False)

    @contextmanager
    def background(self, mode):
        with self.guard:
            granted = mode == "coexist" or not self.count
            if granted and mode == "strict":
                granted = self.lock.acquire(blocking=False)
        try:
            yield granted
        finally:
            if granted and mode == "strict":
                self.lock.release()

    def demanded(self, mode):
        with self.guard:
            return bool(self.count if mode == "strict" else self.interactive)


def _runner(*, background=True):
    from vlm_runtime import VisualRunner

    return VisualRunner(background=background)


def _error(exc):
    text = str(exc).strip()[:300]
    if "://" in text or re.search(r"(?i)password|passwd|authorization", text):
        return "任务 Agent 推理失败，请检查本地模型运行环境"
    return text or type(exc).__name__


class AgentRuntime:
    """Own a single Agent engine without opening the event or media database."""

    def __init__(
        self,
        compute,
        pressure=lambda: False,
        *,
        runner_factory=None,
        mode=None,
        start=True,
    ):
        self.compute = compute
        self.pressure = pressure
        self.factory = runner_factory or _runner
        self.foreground_factory = runner_factory or (lambda: _runner(background=False))
        self.mode = mode or os.getenv("EA_VLM_SCHEDULER", "strict")
        if self.mode not in ("strict", "coexist"):
            raise ValueError("EA_VLM_SCHEDULER 应为 strict 或 coexist")
        self.keep_warm = self.mode == "coexist" and os.getenv("EA_VLM_KEEP_WARM") == "1"
        self.residency_armed = False
        self.next_warm = 0.0
        self.warm_record = {"state": "waiting" if self.keep_warm else "on_demand"}
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.runtime_lock = threading.RLock()
        self.agent_queue = deque()
        self.agent_order = threading.Condition()
        self.agent_wait = max(1, float(os.getenv("EA_VLM_AGENT_WAIT_SECONDS", "240")))
        self.idle_seconds = max(
            0,
            float(
                os.getenv(
                    "EA_VLM_IDLE_SECONDS", "300" if self.mode == "coexist" else "20"
                )
            ),
        )
        self.pressure_seconds = max(0, float(os.getenv("EA_VLM_PRESSURE_SECONDS", "4")))
        self.npu_reserve = (
            max(0, int(os.getenv("EA_VLM_NPU_RESERVE_MIB", "0"))) * 1024**2
        )
        self.cold_budget = max(0, int(os.getenv("EA_VLM_COLD_NPU_MIB", "0"))) * 1024**2
        self.min_available = (
            max(0, int(os.getenv("EA_VLM_MIN_AVAILABLE_MIB", "0"))) * 1024**2
        )
        self.pressure_since = None
        self.next_memory_check = 0.0
        self.memory_reason = ""
        self.runner = None
        self.last_run = 0.0
        self.thread = threading.Thread(
            target=self._maintain, name="agent-residency", daemon=True
        )
        if start:
            self.thread.start()

    def _loaded(self):
        return self.runner is not None and getattr(self.runner, "is_loaded", True)

    def enable_residency(self):
        if self.keep_warm:
            self.residency_armed = True
            self.wake.set()

    def prepare_before_capture(self):
        """Load the single resident engine before continuous camera inference starts."""
        if self.keep_warm:
            with self.runtime_lock:
                self.residency_armed = True
                self._warm_idle_engine(before_capture=True)

    def residency_status(self):
        info = dict(self.warm_record)
        # Polling the UI must not wait behind model loading or an in-flight native
        # request. Report the last warmup receipt while the owner is busy.
        acquired=self.runtime_lock.acquire(blocking=False)
        if acquired:
            try:
                if info['state']=='ready'and not self._loaded():info['state']='waiting'
            finally:self.runtime_lock.release()
        else:info['busy']=True
        return {"enabled": self.keep_warm, **info}

    def _warm_idle_engine(self, *, before_capture=False):
        # Called by _tick while holding the runtime lock and after a pressure check.
        if (
            not self.residency_armed
            or time.monotonic() < self.next_warm
            or (not before_capture and self.compute.demanded(self.mode))
            or self.agent_queue
            or self.stop.is_set()
            or (self._loaded() and self.warm_record["state"] == "ready")
        ):
            return
        self.warm_record = {"state": "warming", "started_at": time.time()}
        try:
            if self.runner is None:
                self.runner = self.factory()
            result = self.runner.text("只回答好。", cancelled=self.foreground_cancelled)
            if not self._loaded():
                raise RuntimeError("任务 Agent 预热进程已退出")
            self.warm_record = {
                "state": "ready",
                "source": "startup_probe",
                "ready_at": time.time(),
                "native_pid": result.get("native_pid"),
                "load_ms": result.get("load_ms"),
                "elapsed_ms": result.get("elapsed_ms"),
            }
            self.last_run = time.monotonic()
        except InterruptedError:
            self._release()
        except Exception as exc:  # noqa: BLE001 -- contain SDK/import failures at the worker boundary
            self._release()
            self.next_warm = time.monotonic() + 30
            self.warm_record = {"state": "retrying", "error": _error(exc)}
            LOG.warning("任务 Agent 后台预热稍后重试：%s", _error(exc))

    def _pressure(self):
        now = time.monotonic()
        if self.pressure():
            if self.pressure_since is None:
                self.pressure_since = now
        else:
            self.pressure_since = None
        if now >= self.next_memory_check:
            self.next_memory_check = now + 1
            self.memory_reason = ""
            try:
                if self.npu_reserve or self.cold_budget:
                    profile = Path(
                        "/sys/kernel/debug/viplite/dev0/mem_profile"
                    ).read_text()
                    numbers = next(
                        values
                        for line in profile.splitlines()
                        if len(values := re.findall(r"0x[0-9a-fA-F]+", line)) >= 3
                    )
                    free = int(numbers[-1], 16) - int(numbers[0], 16)
                    needed = self.npu_reserve + (
                        self.cold_budget if not self._loaded() else 0
                    )
                    if free < needed:
                        self.memory_reason = "NPU 内存低于配置的保留水位"
                if self.min_available:
                    mem = Path("/proc/meminfo").read_text()
                    match = re.search(r"^MemAvailable:\s+(\d+) kB", mem, re.MULTILINE)
                    if not match or int(match[1]) * 1024 < self.min_available:
                        self.memory_reason = "系统可用内存低于配置的保留水位"
            except (OSError, ValueError, StopIteration):
                self.memory_reason = "无法核验配置的可用内存水位"
        if self.memory_reason:
            return self.memory_reason, True
        if self.pressure_since is not None:
            severe = (
                self.mode == "strict"
                or now - self.pressure_since >= self.pressure_seconds
            )
            return "采集积压，等待基础任务释放资源", severe
        return "", False

    def foreground_cancelled(self):
        """Keep a foreground Agent interruptible on shutdown or sustained resource pressure."""
        _, severe = self._pressure()
        # Camera congestion stops admission of the next request. Keeping idle
        # weights uses no compute, whereas aborting the SDK destroys the process
        # and forces another long cold load. Memory/shutdown remain hard stops.
        hard = severe and (not self.keep_warm or bool(self.memory_reason))
        return self.stop.is_set() or hard

    def ranking_cancelled(self):
        """Interrupt an already admitted candidate only for shutdown or sustained pressure."""
        return self.foreground_cancelled()

    @contextmanager
    def ranking_model(self, cancelled=lambda: False):
        """Borrow a hot request; coexist permits camera work, but interactive queries win admission."""
        with ExitStack() as lease:
            if not (
                self.stop.is_set() or cancelled() or self.compute.demanded(self.mode)
            ):
                granted = lease.enter_context(self.compute.background(self.mode))
                if granted and self.runtime_lock.acquire(blocking=False):
                    lease.callback(self.runtime_lock.release)
                    if (
                        not self.agent_queue
                        and not self.compute.demanded(self.mode)
                        and self._loaded()
                        and not self._pressure()[0]
                        and not cancelled()
                        and not self.stop.is_set()
                        and lease.enter_context(self.runner.resident_image())
                    ):
                        try:
                            yield self.runner
                        finally:
                            self.last_run = time.monotonic()
                            if self.ranking_cancelled() or not self._loaded():
                                self._release()
                                self.next_memory_check = 0.0
                            self.wake.set()
                        return
        yield None

    @contextmanager
    def foreground_model(self, *, wait_seconds=None):
        """FIFO Agent admission. In coexist mode borrow the already prepared image engine."""
        wait = self.agent_wait if wait_seconds is None else min(self.agent_wait, max(0.1, float(wait_seconds)))
        deadline = time.monotonic() + wait
        ticket = object()
        with self.agent_order:
            if self.stop.is_set():
                raise RuntimeError("任务 Agent 已停止")
            if len(self.agent_queue) >= 4:
                raise RuntimeError("前台任务排队已满，请稍后再试")
            self.agent_queue.append(ticket)
        self.wake.set()
        try:
            with self.agent_order:
                if not self.agent_order.wait_for(
                    lambda: self.stop.is_set() or self.agent_queue[0] is ticket,
                    timeout=wait,
                ):
                    raise RuntimeError("前台模型排队超时，请稍后再试")
                if self.stop.is_set():
                    raise RuntimeError("任务 Agent 已停止")
            # The two-engine coexist profile does not own the CLIP lock, including during cold load.
            with nullcontext() if self.mode == "coexist" else self.compute:
                if not self.runtime_lock.acquire(
                    timeout=max(0, deadline - time.monotonic())
                ):
                    raise RuntimeError("前台模型排队超时，请稍后再试")
                try:
                    if self.mode == "strict":
                        self._release()
                        self.next_memory_check = 0.0
                    if self.stop.is_set():
                        raise RuntimeError("任务 Agent 已停止")
                    reason, severe = self._pressure()
                    if severe:
                        if not self.keep_warm or self.memory_reason:
                            self._release()
                        raise RuntimeError(reason)
                    if self.runner is None:
                        self.runner = (
                            self.foreground_factory()
                            if self.mode == "strict"
                            else self.factory()
                        )
                    # Both profiles expose the *actual* process to admission accounting; once its
                    # load starts the cold budget must not be counted again against its own allocation.
                    yield self.runner
                finally:
                    if (
                        self.mode == "strict"
                        or self.foreground_cancelled()
                        or not self._loaded()
                    ):
                        self._release()
                        self.next_memory_check = 0.0
                    self.last_run = time.monotonic()
                    self.runtime_lock.release()
        finally:
            with self.agent_order:
                self.agent_queue.remove(ticket)
                self.agent_order.notify_all()
            self.wake.set()

    def _release(self):
        with self.runtime_lock:
            r, self.runner = self.runner, None
            if r is not None and self.keep_warm:
                self.warm_record = {"state": "waiting"}
                self.next_warm = time.monotonic() + 3
            if r is not None and hasattr(r, "close"):
                try:
                    r.close()
                except Exception:
                    LOG.exception("任务 Agent 释放失败")

    def _tick(self):
        # No IO or model allocation is needed until the Agent or its startup probe is used.
        if self.stop.is_set() or (self.runner is None and not self.residency_armed):
            return
        if not self.runtime_lock.acquire(blocking=False):
            return
        try:
            if self.agent_queue:
                return
            reason, severe = self._pressure()
            if severe:
                if not self.keep_warm or self.memory_reason:
                    self._release()
            elif not reason:
                if self.keep_warm:
                    self._warm_idle_engine()
                elif (
                    self.idle_seconds
                    and time.monotonic() - self.last_run >= self.idle_seconds
                ):
                    self._release()
        finally:
            self.runtime_lock.release()

    def _maintain(self):
        try:
            while not self.stop.is_set():
                self.wake.clear()
                try:
                    self._tick()
                except Exception:
                    LOG.exception("任务 Agent 常驻检查失败")
                self.wake.wait(1)
        finally:
            self._release()

    def close(self):
        self.stop.set()
        self.wake.set()
        with self.agent_order:
            self.agent_order.notify_all()
        if self.thread.is_alive():
            self.thread.join(5)
        else:
            self._release()
