"""Pack raw landmarks into (T, 149) features (see FEATURE_CONTRACT.md)."""
import numpy as np

POSE_INDICES = [11, 12, 13, 14, 15, 16]


def pack_features(arrays):
    inference = arrays["inference_ok"]
    count = len(inference)
    features = np.zeros((count, 149), dtype=np.float32)

    # name, first column, end column, flag column, point numbers
    groups = [
        ("left_hand", 0, 63, 144, list(range(21))),
        ("right_hand", 63, 126, 145, list(range(21))),
        ("pose", 126, 144, 146, POSE_INDICES),
    ]
    for name, start, end, flag, points in groups:
        present = inference & arrays[name + "_present"]
        coords = arrays[name + "_landmarks"][:, points, :]
        # Copy coordinates for present frames only; others stay zero
        features[present, start:end] = coords[present].reshape(-1, end - start)
        features[:, flag] = present

    features[:, 147] = inference
    features[:, 148] = 1  # every row here is a real frame

    if not np.isfinite(features).all():
        raise ValueError("features contain NaN or infinity")
    return features
