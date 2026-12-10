"""Experimental B/M/S/I/T hand geometry; independent of frozen word contracts."""
import numpy as np

LETTERS = ('B','M','S','I','T')
CLASSES = ('<blank>','<other>') + LETTERS
VERSION = 'FIVE_STATIC_LETTERS_GEOMETRY128_v1_EXPERIMENTAL'


def pack(z):
    xyz = np.asarray(z['hand_geometry_xyz'])
    mask = np.asarray(z['hand_geometry_valid'])
    if xyz.ndim != 4 or xyz.shape[1:] != (2,21,3) or mask.shape != xyz.shape[:2] or mask.dtype != np.bool_:
        raise ValueError('Expected left/right intrinsic hand geometry and explicit valid masks')
    if not np.isfinite(xyz).all() or np.any(xyz[~mask] != 0):
        raise ValueError('Nonfinite or invented absent-hand coordinates')
    return np.concatenate([xyz.reshape(len(xyz),126),mask.astype(np.float32)],axis=1).astype(np.float32)


def project(text):
    """Keep every focus letter; each contiguous outside-vocabulary run is OTHER.

    These are sequence labels, never invented per-frame alignments. Projected
    CER is not full alphabet CER or isolated-letter accuracy.
    """
    ids=[]
    for char in text.upper():
        token=CLASSES.index(char) if char in LETTERS else 1
        if token!=1 or not ids or ids[-1]!=1:ids.append(token)
    return ids


def projected_text(ids):
    return ''.join(CLASSES[i] if i>=2 else '?' for i in ids if i!=0)


class LetterAccumulator:
    """Timestamped stability/release controller; no name dictionary or completion.

    CTC blank is NOT idle. Repeated identical letters require a confidently OTHER
    handshape or a genuine tracking absence before another stable observation.
    Natural lateral double-letter movements remain unvalidated.
    """
    def __init__(self, hold_ms=250, release_ms=250, threshold=.8, margin=.25):
        self.hold_ms=hold_ms;self.release_ms=release_ms;self.threshold=threshold;self.margin=margin
        self.previous=-1;self.candidate=None;self.since=None;self.released_since=None
        self.last_emitted=None;self.tokens=[];self.status='WAITING'

    def update(self,timestamp,probabilities,valid=True):
        if type(timestamp) is not int or timestamp<=self.previous:raise ValueError('Increasing integer native milliseconds required')
        gap=timestamp-self.previous if self.previous>=0 else 0;self.previous=timestamp
        p=np.asarray(probabilities)
        if p.shape!=(7,) or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1,atol=1e-4):raise ValueError('Seven finite probabilities required')
        if gap>250:self.candidate=None;self.since=None;self.released_since=None
        order=np.argsort(p);winner=int(order[-1]);confident=p[winner]>=self.threshold and p[winner]-p[order[-2]]>=self.margin
        if not valid or (confident and winner==1):
            self.candidate=None;self.since=None;self.status='MISSING_HAND' if not valid else 'OTHER_OR_RELEASE'
            if self.released_since is None:self.released_since=timestamp
            # Missing tracking alone is weaker than an observed OTHER handshape.
            duration=500 if not valid else self.release_ms
            if timestamp-self.released_since>=duration:self.last_emitted=None
            return ''
        self.released_since=None
        if not confident or winner<2:
            self.candidate=None;self.since=None;self.status='UNCERTAIN_OR_CTC_BLANK';return ''
        if self.candidate!=winner:self.candidate=winner;self.since=timestamp
        self.status='STABILIZING'
        if timestamp-self.since>=self.hold_ms and winner!=self.last_emitted:
            text=CLASSES[winner];self.tokens.append(text);self.tokens=self.tokens[-64:]
            self.last_emitted=winner;self.status='EXPERIMENTAL_LETTER_EMITTED';return text
        return ''

    def text(self):return ''.join(self.tokens)
    def clear(self):self.tokens=[];self.candidate=None;self.since=None;self.last_emitted=None;self.released_since=None
