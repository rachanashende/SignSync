"""Experimental streaming control. These rules are NOT learned ASL boundaries.

The controller never translates gloss order into English or guesses numbers/time.
No camera, model, recordings or network access in this module.
"""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np

VERSION = 'ASL_STREAM_CONTROL_v2_EXPERIMENTAL'


@dataclass(frozen=True)
class SegmentPolicy:
    onset_ms: int = 130
    release_ms: int = 650
    pre_roll_ms: int = 200
    min_ms: int = 500
    max_ms: int = 6500
    max_frames: int = 240
    missing_timeout_ms: int = 700
    motion_threshold: float = .45
    emit_tracking_proposals: bool = False


class Segmenter:
    """Timestamp-based onset/hysteresis; missing tracking never means a good sign.

    Payloads are caller-owned immutable raw landmark observations. There is one
    emitted segment ID per onset/release cycle. Consecutive identical signs are
    allowed; no global word-based suppression erases legitimate repetitions.
    """
    def __init__(self, policy=None):
        self.policy = policy or SegmentPolicy()
        self.context = deque(); self.active = []
        self.previous = -1; self.onset = None; self.last_motion = None
        self.last_valid = None; self.counter = 0; self.state = 'WAITING'
        self.quiet_since = None

    def discard(self, reason):
        self.active = []; self.context.clear(); self.onset = None
        self.last_motion = None; self.quiet_since = None; self.state = reason

    def update(self, timestamp, payload, valid, motion):
        if isinstance(timestamp,bool) or not isinstance(timestamp,(int,np.integer)) or timestamp <= self.previous:
            raise ValueError('Strictly increasing integer milliseconds required')
        if timestamp < 0 or not math.isfinite(motion) or motion < 0:
            raise ValueError('Invalid time/motion')
        gap=timestamp-self.previous if self.previous>=0 else 0
        p = self.policy; self.previous = int(timestamp)
        if valid:self.last_valid = timestamp
        if self.active:
            if not valid and (self.last_valid is None or timestamp-self.last_valid >= p.missing_timeout_ms):
                frames=self.active+[(timestamp,payload)]
                self.discard('ABSTAIN_TRACKING_LOST')
                if p.emit_tracking_proposals:
                    self.counter+=1
                    return dict(segment_id=self.counter,start_ms=frames[0][0],end_ms=timestamp,
                        frames=frames,boundary_status='TRACKING_OFFSET_UNVERIFIED',reason='tracking_loss',
                        caption_allowed=False)
                return None
            self.active.append((timestamp,payload))
            if timestamp-self.active[0][0] > p.max_ms or len(self.active)>p.max_frames:
                self.discard('ABSTAIN_SEGMENT_LIMIT');return None
            if not valid:self.quiet_since=None
            elif motion >= p.motion_threshold:self.last_motion=timestamp;self.quiet_since=None
            elif self.quiet_since is None or gap>250:self.quiet_since=timestamp
            # Invalid observations do not establish a reliable release boundary.
            if valid and self.quiet_since is not None and timestamp-self.quiet_since >= p.release_ms:
                frames=self.active;self.active=[];self.onset=None;self.context.clear()
                self.quiet_since=None
                self.state='WAITING';self.counter+=1
                return dict(segment_id=self.counter,start_ms=frames[0][0],end_ms=timestamp,
                    frames=frames,boundary_status='HEURISTIC_UNVERIFIED',reason='motion_release',caption_allowed=True)
            self.state='ACTIVE' if valid else 'QUALITY_HOLD'
            return None
        self.context.append((timestamp,payload))
        while self.context and timestamp-self.context[0][0] > p.pre_roll_ms:self.context.popleft()
        if valid and motion >= p.motion_threshold:
            if self.onset is None:self.onset=timestamp
            if timestamp-self.onset >= p.onset_ms:
                self.active=list(self.context);self.last_motion=timestamp;self.state='ACTIVE'
        else:
            self.onset=None;self.state='WAITING' if valid else 'NO_RELIABLE_HANDS'
        return None


def motion_observation(current, previous, dt_ms):
    """Use same anatomical side only, in body-relative XY and intrinsic hand XYZ.

    No motion is interpolated across missing hands or gaps >250ms. This score
    is an engineering activity cue, not a trained idle detector or ASL classifier.
    """
    if previous is None or not 0 < dt_ms <= 250:return 0.
    speeds=[]
    for side in range(2):
        if current['hand_geometry_valid'][side] and previous['hand_geometry_valid'][side]:
            intrinsic=np.mean(np.linalg.norm(current['hand_geometry_xyz'][side]-previous['hand_geometry_xyz'][side],axis=-1))*.2
            body=0.
            if current['hand_body_valid'][side] and previous['hand_body_valid'][side]:
                body=float(np.mean(np.linalg.norm(current['hand_body_xy'][side]-previous['hand_body_xy'][side],axis=-1)))
            speeds.append((intrinsic+body)*1000/dt_ms)
    return max(speeds,default=0.)


class CaptionStream:
    """Evidence-preserving literal tokens. This is not contextual translation."""
    def __init__(self, max_tokens=32):
        self.tokens=deque(maxlen=max_tokens);self.seen=deque(maxlen=256)

    def push(self, event):
        key=(event['stream'],event['segment_id'])
        if key in self.seen:return False
        self.seen.append(key)
        if not event.get('accepted'):return False
        if event['stream'] not in ('word','fingerspelling'):return False
        text=event.get('text','').strip()
        if not text:return False
        self.tokens.append(text);return True

    def text(self):return ' '.join(self.tokens)
    def clear(self):self.tokens.clear()  # Keep event identities: clearing is not a replay.


class CTCAccumulator:
    """Greedy frame accumulation with timestamps; preserves blank-separated repeats.

    For a causal model emitting one logit per NEW frame. Bidirectional whole-window
    logits must not be fed as if causal; use one whole-segment decode instead.
    """
    def __init__(self, characters, blank=0):
        self.characters=characters;self.blank=blank;self.last_id=blank;self.last_time=-1;self.output=[]

    def append(self,timestamp,token_id):
        if timestamp < self.last_time:raise ValueError('Nonmonotonic CTC frame')
        if timestamp == self.last_time:return ''
        self.last_time=timestamp
        added=''
        if token_id != self.blank and token_id != self.last_id:
            added=self.characters.get(token_id,'\ufffd');self.output.append(added)
        self.last_id=token_id
        return added
