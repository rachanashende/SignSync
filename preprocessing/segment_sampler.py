"""Choose which source frames fill the model's 60 slots (see FEATURE_CONTRACT.md)."""
import numpy as np

SLOTS = 60
MAX_TIMESTAMP_MS = (2**53 - 1) // (SLOTS - 1)


def resample_slots(timestamps):
    """Return 60 source indices; -1 marks a padding slot."""
    times = np.asarray(timestamps)

    # Reject bad input
    if times.ndim != 1 or times.dtype != np.int64 or len(times) == 0:
        raise ValueError("timestamps must be a non-empty 1-D int64 array")
    if times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("timestamps must be non-negative and strictly increasing")
    if times[-1] > MAX_TIMESTAMP_MS:
        raise ValueError("timestamp is too large")

    # Short clip: keep every frame, then pad with -1
    if len(times) < SLOTS:
        real = np.arange(len(times), dtype=np.int64)
        padding = np.full(SLOTS - len(times), -1, dtype=np.int64)
        return np.concatenate([real, padding])

        # Long clip: pick the nearest source frame for each slot
    slots = []
    for k in range(SLOTS):
        target = 59 * times[0] + k * (times[-1] - times[0])
        distance = np.abs(59 * times - target)
        slots.append(np.argmin(distance))
    return np.array(slots, dtype=np.int64)