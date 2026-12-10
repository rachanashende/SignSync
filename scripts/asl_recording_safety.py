"""Input safety only: never changes the frozen feature layout or observations."""
import numpy as np


def validate_frames(buffer):
    previous = -1
    for timestamp, packed, ok in buffer.frames:
        if (isinstance(timestamp, (bool, np.bool_)) or not isinstance(timestamp, (int, np.integer))
                or timestamp <= previous or timestamp > (2**53-1)//59):
            raise ValueError('Invalid/unordered timestamp or unsafe JS integer range')
        previous = timestamp
        if not isinstance(ok, (bool, np.bool_)):
            raise ValueError('Inference status must be Boolean')
        for group, count in (('left_hand',21), ('right_hand',21), ('pose',33)):
            if not isinstance(packed,dict) or not {group+'_landmarks',group+'_present'} <= packed.keys():
                raise ValueError('Missing raw landmark fields: '+group)
            xyz = packed[group+'_landmarks']; present = packed[group+'_present']
            if (not isinstance(xyz,np.ndarray) or xyz.shape != (count,3)
                    or xyz.dtype != np.float32 or not np.isfinite(xyz).all()):
                raise ValueError('Invalid raw coordinates: '+group)
            if not isinstance(present,(bool,np.bool_)) or (present and not ok):
                raise ValueError('Invalid presence/inference mask: '+group)
            if not present and np.any(xyz != 0):
                raise ValueError('Absent landmarks must be zero-filled: '+group)


def readiness(buffer, min_frames=8, min_seconds=.5):
    """Engineering guard, NOT a learned boundary/idle detector."""
    validate_frames(buffer)
    return buffer.readiness(min_frames, min_seconds, isolated=True)
