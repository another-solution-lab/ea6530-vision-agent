"""Build short, searchable motion episodes and optionally attach a visual-task alert."""

import math
from pathlib import Path

from event_detector import EventDetector, encode_observation
from structured_engine.best_shot import frame_sharpness
from task_plan import validate_plan


class MotionIndexer:
    """One instance per camera stream session. Inputs have real source PTS."""

    min_motion = 0.006
    publish_after = 2.0
    quiet_gap = 4.5
    repeat_after = 30.0

    def __init__(self, clip):
        self.clip = clip
        self.last_pts = -math.inf
        self.last_encoded = -math.inf
        self.alert_generation = None
        self.detector = None
        self.task_plan = None
        self.alert_enabled = False
        self._clear_episode()

    def _clear_episode(self):
        self.start = None
        self.start_pts = None
        self.last_motion = -math.inf
        self.frames = []
        self.published = False
        self.published_end = -math.inf
        self.alerted = False
        if self.detector is not None and self.task_plan is None:
            self.detector.reset()

    def _publish(self, alert=None):
        if self.published or not self.frames:
            return None
        event = self._event(self.frames, alert)
        self.published = True
        self.published_end = event["end_offset"]
        self.frames = []
        return event

    def _event(self, frames, alert):
        first, last = frames[0], frames[-1]
        # Best-Shot sharpness selection replaces legacy max(motion) which picked the blurriest frame 64.5% of the time!
        def _shot_key(f):
            jpg = f.get("jpeg")
            sh = frame_sharpness(jpg) if jpg else 0.0
            return (sh, f["scores"]["motion"])
        peak = max(frames, key=_shot_key)
        evidence = {f["offset"]: f for f in (first, peak, last)}
        if alert:
            offsets = set(alert["evidence_offsets"])
            evidence.update((f["offset"], f) for f in frames if f["offset"] in offsets)

        return dict(
            event_type="motion",
            state="recorded",
            reason="相邻采样画面的像素变化达到运动阈值",
            start=first["timestamp"],
            end=last["timestamp"],
            peak=peak["timestamp"],
            start_offset=first["offset"],
            end_offset=last["offset"],
            peak_offset=peak["offset"],
            keyframe=peak["keyframe"],
            evidence=list(sorted(evidence.values(), key=lambda f: f["offset"])),
            alerts=[alert] if alert else [],
            scores={"peak_motion": peak["scores"]["motion"]},
            thresholds={"min_motion": self.min_motion},
        )

    @staticmethod
    def _add_event(result, event):
        if event is None:
            return
        if result["event"] is None:
            result["event"] = event
        elif result["event"]["event_type"] == "semantic" and event["event_type"] == "motion":
            result["extra_events"].append(result["event"])
            result["event"] = event
        else:
            result["extra_events"].append(event)

    def observe(self, image, info, *, alert_enabled, alert_generation, task_plan=None):
        pts, ts, motion = (float(info[k]) for k in ("offset", "timestamp", "motion"))
        if not all(map(math.isfinite, (pts, ts, motion))) or not 0 <= motion <= 1:
            raise ValueError("采样时间或运动比例无效")
        result = dict(
            status="idle",
            scores={"source": "motion_gate", "motion": motion},
            event=None,
            alert=None,
            extra_events=[],
        )
        if pts <= self.last_pts:
            result["scores"]["source"] = "source_rate_gate"
            return result
        self.last_pts = pts
        if alert_enabled and task_plan != self.task_plan:
            normalized = validate_plan(task_plan) if task_plan is not None else None
            if normalized != self.task_plan:
                self.task_plan = normalized
                self.detector = None
                self.alerted = False
        if self.alert_generation != alert_generation or self.alert_enabled != alert_enabled:
            self.alerted = False
            if self.detector is not None:
                self.detector.reset()
            self.alert_generation = alert_generation
            self.alert_enabled = alert_enabled
        if self.start is not None and (
            pts - self.last_motion > self.quiet_gap
            or pts - self.start_pts >= self.repeat_after
        ):
            result["event"] = self._publish()
            self._clear_episode()
        moving = motion >= self.min_motion
        semantic = alert_enabled and self.task_plan is not None
        if moving:
            self.last_motion = pts
        else:
            if self.start is not None and pts - self.start_pts >= self.publish_after:
                self._add_event(result, self._publish())
            if not semantic:
                return result
        # Both consumers share the same sample slot and encoded observation.
        interval = min(4.0, max(1.0, float(info.get("image_interval_seconds", 1.0))))
        if pts - self.last_encoded < interval - 1e-8:
            result["scores"]["source"] = "source_rate_gate"
            return result
        if moving and self.start is None:
            self.start, self.start_pts = ts, pts
        need_alert = semantic or (alert_enabled and not self.alerted)
        if self.published and not need_alert:
            result.update(status="motion", scores={"source": "motion_continues", "motion": motion})
            return result
        jpeg = (
            image
            if isinstance(image, bytes)
            else info.get("jpeg") or Path(image).read_bytes()
        )
        self.last_encoded = pts
        observed = encode_observation(self.clip, jpeg, info, allow_crop=need_alert and not semantic)
        result.update(status="motion", scores=observed["scores"])
        alert = None
        if need_alert:
            if self.detector is None:
                self.detector = EventDetector(self.clip, task_plan=self.task_plan, max_gap=self.quiet_gap)
            comparison = self.detector.observe(jpeg, info, prepared=observed)
            result.update(status=comparison["status"], scores=comparison["scores"])
            if comparison["event"]:
                event = comparison["event"]
                alert = dict(
                    type="parcel",
                    generation=alert_generation,
                    motion_start=self.start,
                    start=event["start"],
                    end=event["end"],
                    time=event["peak"],
                    peak_offset=event["peak_offset"],
                    scores=event["scores"],
                    reason=event["reason"],
                    evidence_offsets=[f["offset"] for f in event["evidence"]],
                )
                if semantic:
                    label = self.task_plan["condition"]
                    alert.update(type="semantic", label=label, condition=label,
                                 negative_condition=self.task_plan["negative_condition"],
                                 thresholds=event["thresholds"])
                    in_motion = (moving and event["start_offset"] >= self.start_pts and
                                 all(f["scores"]["motion"] >= self.min_motion for f in event["evidence"]))
                    if not in_motion:
                        alert["motion_start"] = event["start"]
                        self._add_event(result, dict(event, event_type="semantic", label=label,
                                                     state="recorded", alerts=[alert]))
                        alert = None
                else:
                    self.alerted = True
        if not moving:
            return result
        if self.published:
            if alert and max(alert["evidence_offsets"]) > self.published_end:
                # New activity happened after the initial short clip. Preserve the
                # specific frames and video where the alert was actually observed.
                alert.update(episode_start=self.start, motion_start=event["start"])
                self._add_event(result, self._event(event["evidence"], alert))
            else:
                result["alert"] = alert
        else:
            self.frames.append(observed)
            if alert or pts - self.start_pts >= self.publish_after:
                self._add_event(result, self._publish(alert))
        return result

    def flush(self):
        event = self._publish()
        self._clear_episode()
        if self.detector is not None:
            self.detector.reset()
        self.last_encoded = self.last_pts = -math.inf
        return dict(status="idle", scores={}, event=event, alert=None, extra_events=[])
