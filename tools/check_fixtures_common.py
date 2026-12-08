"""Shared loader for the private raw landmark files."""
import numpy as np


def load_raw(path):
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    # Only pose points 11-16 are stored; put them back in a 33-point layout
    pose = np.zeros((len(arrays["inference_ok"]), 33, 3), dtype=np.float32)
    pose[:, arrays["pose_indices"]] = arrays["pose_upper_landmarks"]
    arrays["pose_landmarks"] = pose
    return arrays
