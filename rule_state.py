"""Temporal rules over explicit, person-bound observations. No model or media side effects."""
from collections import deque
import math

from detection_rules import validate_rule


def in_zone(box, polygon):
    x, y = (box[0]+box[2])/2, box[3]
    inside = False
    for i, a in enumerate(polygon):
        b = polygon[(i+1)%len(polygon)]
        cross = (b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0])
        if abs(cross)<1e-9 and min(a[0],b[0])-1e-9<=x<=max(a[0],b[0])+1e-9 and min(a[1],b[1])-1e-9<=y<=max(a[1],b[1])+1e-9:
            return True
        if (a[1]>y)!=(b[1]>y) and x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:
            inside = not inside
    return inside


LABELS = {
    "person_presence":"人物出现", "person_dwell":"人物持续停留", "delivery_arrival":"疑似快递到访",
    "vehicle_entry":"车辆到访", "vehicle_dwell":"车辆持续占位", "pet_entry":"宠物进入区域",
    "object_left":"物品留置", "object_removed":"物品被取走",
}


class RuleState:
    def __init__(self, plan, *, max_gap=3.1):
        self.plan = validate_rule(plan)
        self.max_gap = max_gap
        self.last_offset = None
        self.windows = {}
        self.outside = {}
        self.armed = not self.plan['require_transition']
        self.empty_samples = 0
        self.baseline = {}
        self.last_alert = {}
        self.triggered = set()
        self.last_notification=-math.inf
        self.entered_at={}
        self.status = 'observing'
        self.restored_latch = False
        self.restored_notice = None

    def restore(self, checkpoint):
        if checkpoint:
            self.restored_latch = bool(checkpoint.get('latched'))
            self.restored_notice = checkpoint.get('notification_time')

    def checkpoint(self, frame):
        notice = (float(frame['timestamp']) - (float(frame['offset']) - self.last_notification)
                  if math.isfinite(self.last_notification) else self.restored_notice)
        return {'latched': self.restored_latch or bool(self.triggered),
                'notification_time': round(notice, 3) if notice is not None else None}

    def reset_continuity(self):
        self.windows.clear()
        self.outside.clear()
        self.empty_samples = 0
        self.armed = not self.plan['require_transition']
        self.baseline.clear()
        self.entered_at.clear()

    def _match(self, obj):
        if obj.get('label') not in self.plan['targets']:
            return False
        if not in_zone(obj['bbox'], self.plan['zone']):
            self.outside[obj['track_id']] = self.last_offset
            return False
        attrs = obj.get('attributes',{})
        for key, value in self.plan['attributes'].items():
            if attrs.get(key) is None:
                return None
            if attrs[key] != value:
                return False
        for group in self.plan['carry_items']:
            if not any(item in obj.get('carrying',[]) for item in group):
                return False if obj.get('carry_known') is True else None
        if self.plan['kind'] in ('object_left','object_removed','vehicle_dwell'):
            if obj.get('stationary') is not True:
                return None if obj.get('stationary') is None else False
        if self.plan['kind'] in ('object_left','object_removed') and obj.get('owner_track_id') is not None:
            return False
        return True

    def _observe_window(self, key, frame):
        t = frame['offset']
        w = self.windows.get(key)
        if w is None or t-w['last']>self.max_gap:
            w = {'first':t,'last':t,'count':0,'frames':deque(maxlen=3)}
            self.windows[key] = w
        w['last']=t;w['count']+=1;w['frames'].append(frame)
        return w

    def _ready(self, key, w, t):
        return (w['count']>=self.plan['min_observations']
                and t-w['first']+1e-8>=self.plan['duration_seconds']
                and key not in self.triggered
                and t-self.last_notification>=self.plan['cooldown_seconds']
                and t-self.last_alert.get(key,-math.inf)>=self.plan['cooldown_seconds'])

    def _trigger(self, key, frames, w, t):
        self.triggered.add(key);self.last_alert[key]=t
        self.last_notification=t
        self.status='triggered'
        return {'label':LABELS[self.plan['kind']], 'kind':self.plan['kind'], 'track_id':key,
                'duration_seconds':round(t-w['first'],3), 'observation_count':w['count'],
                'evidence':[frames[0],frames[-1]], 'condition_started_offset':w['first']}

    def observe(self, objects, frame, *, quality=True, absence_verified=False):
        t = float(frame['offset'])
        if not math.isfinite(t) or (self.last_offset is not None and t<=self.last_offset):
            return []
        if self.last_offset is not None and t-self.last_offset>self.max_gap:
            self.reset_continuity()
        self.last_offset=t
        if self.restored_notice is not None:
            self.last_notification = t - max(0, float(frame['timestamp']) - self.restored_notice)
            self.restored_notice = None
        if not quality:
            self.windows.clear()
            self.empty_samples=0
            self.status='uncertain'
            return []
        arrival=self.plan['require_transition'] and self.plan['kind'] in ('person_presence','delivery_arrival','vehicle_entry','pet_entry')
        for obj in objects:
            if obj.get('label') in self.plan['targets']:
                if in_zone(obj['bbox'],self.plan['zone']):self.entered_at.setdefault(obj['track_id'],t)
                else:self.entered_at.pop(obj['track_id'],None)
        decisions = [(o,self._match(o)) for o in objects]
        if arrival:
            decisions=[(o,False if t-self.entered_at.get(o['track_id'],t)>12 else m)for o,m in decisions]
        matches = [o for o,m in decisions if m is True]
        unknown = any(m is None for _,m in decisions)
        kind=self.plan['kind']
        if self.restored_latch:
            # Tracking IDs and evidence windows cannot survive a source restart.
            # Re-arm only after a fresh, unambiguous opposite state is observed.
            opposite = bool(matches) if kind == 'object_removed' else not matches
            if not unknown and opposite:
                self.empty_samples += 1
            else:
                self.empty_samples = 0
            if self.empty_samples >= self.plan['min_observations']:
                self.restored_latch = False
                self.empty_samples = 0
                if kind != 'object_removed':
                    self.armed = True
            self.status = 'recovering'
            return []
        if kind=='object_removed':
            return self._removal(matches,unknown,frame,absence_verified)
        current = {o['track_id'] for o in matches}
        for key in list(self.windows):
            if key not in current:
                self.windows.pop(key,None)
        if not current and not unknown:
            self.empty_samples+=1
            if self.empty_samples>=self.plan['min_observations']:
                self.armed=True
                self.triggered.clear()
            self.status='watching'
        else:
            self.empty_samples=0
            if unknown and not current:self.status='uncertain'
        out=[]
        for obj in matches:
            key=obj['track_id']
            if self.plan['require_transition'] and not (self.armed or key in self.outside):
                self.status='establishing_baseline'
                continue
            w=self._observe_window(key,frame)
            if self._ready(key,w,t):out.append(self._trigger(key,list(w['frames']),w,t))
            elif key not in self.triggered:self.status='tracking'
        # Bound long-running cameras even when many distinct track IDs pass through.
        visible_ids={obj['track_id'] for obj in objects}
        self.entered_at={k:v for k,v in self.entered_at.items()if k in visible_ids or t-v<=120}
        stale=[k for k,stamp in self.last_alert.items() if k not in visible_ids and t-stamp>max(120,self.plan['cooldown_seconds'])]
        for key in stale:self.last_alert.pop(key,None);self.triggered.discard(key);self.outside.pop(key,None)
        for key,stamp in list(self.outside.items()):
            if key not in visible_ids and t-stamp>120:self.outside.pop(key,None)
        return out

    def _removal(self, matches, unknown, frame, verified):
        t=frame['offset']
        if matches:
            for obj in matches:
                key=obj['track_id'];w=self._observe_window(key,frame)
                if w['count']>=self.plan['min_observations']:
                    self.baseline[key]=list(w['frames'])[-1]
                    self.triggered.discard('absence')
            self.windows.pop('absence',None)
            self.status='watching'
            return []
        if not self.baseline or unknown or not verified:
            self.windows.pop('absence',None)
            self.status='uncertain' if self.baseline else 'establishing_baseline'
            return []
        w=self._observe_window('absence',frame)
        if not self._ready('absence',w,t):return []
        before=max(self.baseline.values(),key=lambda f:f['offset'])
        out=self._trigger('absence',[before,frame],w,t)
        self.baseline.clear()
        return [out]
