"""Shoulder-relative XY normalization (apply exactly once)."""
import numpy as np

# start column, end column, flag column
GROUPS = [(0, 63, 144), (63, 126, 145), (126, 144, 146)]
MIN_SCALE = 0.001


def normalize_shoulders(features):
    """Return a normalized copy; frames without usable shoulders stay unchanged."""
    out = features.copy()
    for i, row in enumerate(features):
        if row[148] == 0 or row[146] == 0:  # padding, or no pose
            continue
        left = row[126:128].astype(np.float64)
        right = row[129:131].astype(np.float64)
        origin = (left + right) / 2
        scale = np.linalg.norm(left - right)
        if not np.isfinite(scale) or scale <= MIN_SCALE:
            continue

        new_row = row.copy()
        with np.errstate(over="ignore"):
            for start, end, flag in GROUPS:
                if row[flag] == 1:
                    for axis in (0, 1):  # X, then Y; Z is never changed
                        cols = slice(start + axis, end, 3)
                        new_row[cols] = (row[cols].astype(np.float64) - origin[axis]) / scale
        if np.isfinite(new_row).all():  # otherwise keep the whole frame as it was
            out[i] = new_row
    return out
