"""Raw landmarks -> final (60, 149) model input."""
import numpy as np

from feature_packing import pack_features
from segment_sampler import resample_slots
from shoulder_norm import normalize_shoulders


def preprocess(arrays):
    packed = pack_features(arrays)
    slots = resample_slots(arrays["timestamps_ms"])
    selected = np.zeros((60, 149), dtype=np.float32)  # padding stays zero
    real = slots >= 0
    selected[real] = packed[slots[real]]
    return {
        "pre_resampling": packed,
        "source_slots": slots,
        "pre_normalization": selected,
        "final": normalize_shoulders(selected),
    }
