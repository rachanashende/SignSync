"""Capture eligibility only; no feature changes or claim of ASL correctness."""
import numpy as np
from camera_framing_readiness import reason as preflight_reason


def frame_reason(packed):
    """A one-handed sign is valid. A detected clipped hand is not safe framing."""
    if not packed.get('pose_present', False):
        return 'Keep shoulders visible; move camera back or lower it'
    pose = np.asarray(packed.get('pose_landmarks'))
    if pose.shape != (33, 3) or not np.isfinite(pose).all():
        return 'Invalid pose tracking'
    if np.any(pose[[11, 12], :2] < .02) or np.any(pose[[11, 12], :2] > .98):
        return 'Keep both shoulders inside the guide'
    detected = 0
    for side in ('left_hand', 'right_hand'):
        if not packed.get(side + '_present', False):
            continue
        detected += 1
        hand = np.asarray(packed.get(side + '_landmarks'))
        if hand.shape != (21, 3) or not np.isfinite(hand).all():
            return 'Invalid hand tracking'
        if np.any(hand[:, :2] < .02) or np.any(hand[:, :2] > .98):
            return 'Hand near/outside edge: move back or lower camera'
    return '' if detected else 'No hands visible: show signing hands inside guide'


class FramingGate:
    """Require a brief both-hand framing check, then permit one-handed signs."""
    def __init__(self, hold_ms=800):
        self.hold_ms = hold_ms
        self.since = None
        self.previous = -1
        self.armed = False
        self.message = 'Before signing: show BOTH hands and shoulders inside guide'

    def update(self, timestamp, packed, inference_ok=True):
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, np.integer)) or timestamp <= self.previous:
            raise ValueError('Increasing integer camera timestamps required')
        gap = timestamp - self.previous if self.previous >= 0 else 0
        self.previous = int(timestamp)
        if not self.armed:
            reason = preflight_reason(packed) if inference_ok else 'Tracking error; framing blocked'
            if reason or gap > 250:
                self.since = None
            elif self.since is None:
                self.since = timestamp
            if self.since is not None and timestamp - self.since >= self.hold_ms:
                self.armed = True
            self.message = reason or ('READY: sign once, then hold still with hands visible' if self.armed else 'Hold BOTH hands visible briefly; framing check in progress')
            return False  # First accepted frame is AFTER the completed preflight.
        self.message = frame_reason(packed) if inference_ok else 'Tracking error: input ineligible'
        return not self.message


def segment_coverage(segment):
    frames = segment['frames']
    if not frames:
        return 0.
    return sum(bool(ok) and not frame_reason(packed) for _, (packed, ok) in frames) / len(frames)
