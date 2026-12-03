"""Fuse indexed full frames with one spatially incomplete motion crop."""
import re

POS_MARGIN = 0.02
COUNTER_MARGIN = 0.04
MAX_FRAME_GAP = 1.8  # Matches the capture-side state machine.
RELATION = re.compile(
    '跌倒|倒下|摔倒|取走|离开|进入|闯入|尾随|遗留|打架|手里|抱着|拿着|递给|从.+到'
)


def positive(frame, floor):
    neg = frame['counter_cosine']
    return frame['cosine'] >= floor and (neg is None or frame['cosine'] >= neg + POS_MARGIN)


def negative(frame, floor, margin):
    neg = frame['counter_cosine']
    return neg is not None and neg >= floor and neg >= frame['cosine'] + margin


def classify(series, anchors, roi, *, threshold, hold, seconds, prompt):
    """ROI and its parent frame count as one instant. They never add to strong_hits."""
    timeline = [f['offset'] for f in series]
    gaps = [b-a for a, b in zip(timeline, timeline[1:])]
    duration = timeline[-1] - timeline[0] if timeline else 0
    independent = len(set(timeline))
    contiguous = independent >= 2 and max(gaps, default=0) <= MAX_FRAME_GAP
    strong_times = {f['offset'] for f in series if positive(f, threshold)}
    all_held = bool(series) and all(f['cosine'] >= hold for f in series)
    strong_anchors = {f['offset'] for f in anchors if positive(f, threshold)}
    counter_anchors = {f['offset'] for f in anchors if negative(f, threshold, COUNTER_MARGIN)}
    anchor_count = len({f['offset'] for f in anchors})

    roi_vote = 'unavailable'
    if roi is not None:
        source = next(f for f in series if f['frame_id'] == roi['frame_id'])
        roi['full_cosine'] = source['cosine']
        roi['full_counter_cosine'] = source['counter_cosine']
        if positive(roi, threshold) and positive(source, threshold):
            roi_vote = 'paired_positive'
        elif negative(roi, threshold, COUNTER_MARGIN) and negative(source, threshold, COUNTER_MARGIN):
            roi_vote = 'paired_counter'
        else:
            roi_vote = 'unpaired_or_weak'
        roi['vote'] = roi_vote

    oppose = any(negative(f, threshold, COUNTER_MARGIN) for f in series)
    sufficient = contiguous and duration + 1e-6 >= seconds
    state, reason, rule = 'pending', '时序或视觉证据不足', 'insufficient'
    if RELATION.search(prompt):
        reason, rule = '画面命中，动作过程或物体与人的关系仍需核对录像', 'needs_video'
    elif not sufficient:
        reason, rule = '至少需要两个不同时刻、连续采样并达到规则持续时长', 'insufficient_time'
    elif anchor_count >= 2:
        all_positive = len(strong_anchors) == anchor_count
        all_counter = len(counter_anchors) == anchor_count
        # If a representative frame is borderline, require same-instant spatial agreement.
        roi_supports = (roi_vote == 'paired_positive' and bool(strong_anchors) and
                        all(positive(f, hold) for f in anchors))
        roi_contradicts = (roi_vote == 'paired_counter' and len(counter_anchors) >= 2 and
                           all(negative(f, threshold, POS_MARGIN) for f in anchors))
        if len(strong_times) >= 2 and all_held and not oppose and (all_positive or roi_supports):
            state = 'confirmed'
            rule = 'full_positive' if all_positive else 'roi_corrob_positive'
            reason = ('持续时间达标，整帧关键帧一致支持' if all_positive
                      else '连续整帧命中，运动区域与其原始整帧同时支持临界关键帧判定')
        elif not strong_times and (all_counter or roi_contradicts):
            state = 'filtered'
            rule = 'full_counter' if all_counter else 'roi_corrob_counter'
            reason = ('多张关键帧一致支持反证，期间没有整帧强正证' if all_counter
                      else '多张整帧支持反证，运动区域与其原始整帧共同补足临界反证')
        elif strong_times and oppose:
            reason, rule = '同一事件区间内同时存在整帧强正证与强反证', 'conflicting_full_frames'
    return {
        'state': state, 'reason': reason, 'decision_rule': rule,
        'verdict': {'pending': 'uncertain', 'confirmed': 'supported', 'filtered': 'contradicted'}[state],
        'strong_hits': len(strong_times), 'strong_keyframes': len(strong_anchors),
        'strong_counter_keyframes': len(counter_anchors), 'roi_vote': roi_vote,
        'duration_s': duration, 'required_duration_s': seconds, 'independent_times': independent,
        'max_frame_gap_s': max(gaps, default=0), 'continuity_limit_s': MAX_FRAME_GAP,
        'entry_threshold': threshold, 'hold_threshold': hold,
        'positive_margin': POS_MARGIN, 'counter_margin': COUNTER_MARGIN,
    }
