"""Bound the metadata backlog between live video capture and inference."""

from collections import deque
from threading import Condition, Thread


def buffered_live_frames(
    iterator, stop_event, on_depth, limit=256, on_drop=None,
    *, burst_limit=None, burst_active=None,
):
    """Yield upstream items in order, with at most 'limit' waiting in memory.

    The producer alone advances and closes the source. The source must observe
    the shared stop_event while waiting for input (as iter_frames does). An
    external stop lets it finish sealing recordings and drains its final items.
    Early consumer exit requires close() on this wrapper, typically in finally.
    on_depth(int) is an optional fast, thread-safe gauge for queued metadata.
    In live mode on_drop discards the oldest waiting frame instead of blocking capture.
    burst_active may raise the live limit while the consumer is busy or catching up.
    Items are passed through unchanged, including their capture_drops counters.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if burst_active is not None and (
        on_drop is None
        or not callable(burst_active)
        or not isinstance(burst_limit, int)
        or isinstance(burst_limit, bool)
        or burst_limit < limit
    ):
        raise ValueError("live burst mode requires on_drop and an integer burst_limit >= limit")
    waiting = deque()
    changed = Condition()
    finished = cancelled = False
    failure = None

    def report_depth():
        if on_depth is not None:
            on_depth(len(waiting))

    def produce():
        nonlocal finished, failure
        source = None
        try:
            source = iter(iterator)
            while True:
                with changed:
                    changed.wait_for(
                        lambda: cancelled or on_drop is not None or len(waiting) < limit
                    )
                    if cancelled:
                        break
                try:
                    item = next(source)
                except StopIteration:
                    break
                with changed:
                    if cancelled:
                        break
                    in_burst = burst_active is not None and burst_active()
                    capacity = burst_limit if in_burst else limit
                    if len(waiting) >= capacity and on_drop is not None:
                        on_drop(waiting.popleft())
                    waiting.append(item)
                    report_depth()
                    changed.notify_all()
        except BaseException as exc:
            failure = exc
        finally:
            try:
                close = getattr(source, "close", None)
                if close is not None:
                    close()
            except BaseException as exc:
                if failure is None:
                    failure = exc
            finally:
                with changed:
                    finished = True
                    changed.notify_all()

    worker = Thread(target=produce, name="live-frame-spool", daemon=True)
    worker.start()
    try:
        while True:
            with changed:
                changed.wait_for(lambda: waiting or finished)
                if not waiting:
                    break
                item = waiting.popleft()
                report_depth()
                changed.notify_all()
            yield item
        if failure is not None:
            raise failure
    finally:
        with changed:
            cancelled = True
            if not finished:
                stop_event.set()
            waiting.clear()
            changed.notify_all()
        worker.join()
        if on_depth is not None:
            on_depth(0)
