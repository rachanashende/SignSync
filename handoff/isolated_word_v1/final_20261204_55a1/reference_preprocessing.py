"""Frozen isolated-word Python reference, source-extracted; NumPy only.
Not a continuous-sentence contract. No downloads, models or dataset on import.
"""
import numpy as np

POSE_INDICES = [11,12,13,14,15,16]
MASK_COLUMNS = {"left_hand_present":144,"right_hand_present":145,"pose_present":146,"inference_ok":147,"is_real_frame":148}
MIN_SCALE = .001
GROUPS = ((0,63,144),(63,126,145),(126,144,146))
Z_COLUMNS = list(range(2,144,3))


def frame_features(arrays):
    """144 coordinates + 5 explicit flags, in the contract's exact order."""
    count = len(arrays["frame_indices"])
    features = np.zeros((count, 149), dtype="<f4")
    inference = arrays["inference_ok"]
    for group, start, end, indices in (
        ("left_hand", 0, 63, list(range(21))),
        ("right_hand", 63, 126, list(range(21))),
        ("pose", 126, 144, POSE_INDICES),
    ):
        mask = inference & arrays[f"{group}_present"]
        coordinates = arrays[f"{group}_landmarks"][:, indices, :]
        features[mask, start:end] = coordinates[mask].reshape((-1, end - start))
        features[:, MASK_COLUMNS[f"{group}_present"]] = mask
    features[:, 147] = inference
    features[:, 148] = 1
    if not np.isfinite(features).all():
        raise ValueError("Non-finite feature values; refusing export.")
    return features


def resample_slots(timestamps):
    """Nearest source timestamp, earlier tie; short sequences retain timing + pad."""
    times = np.asarray(timestamps)
    if times.ndim != 1 or times.dtype != np.int64 or len(times) == 0:
        raise ValueError("Expected nonempty int64 timestamps.")
    if times[0] < 0 or not np.all(np.diff(times) > 0):
        raise ValueError("Timestamps must be nonnegative and strictly increasing.")
    if int(times[-1]) > (2**53 - 1) // 59:
        raise ValueError("Timestamp range exceeds exact JavaScript integer arithmetic for this algorithm.")
    if len(times) < 60:
        return np.concatenate([np.arange(len(times), dtype=np.int64),
                               np.full(60 - len(times), -1, dtype=np.int64)])
    # Integer target numerators avoid Python/JavaScript rounding differences.
    return np.asarray([np.argmin(np.abs(59 * times - (59 * times[0] + index * (times[-1] - times[0]))))
                       for index in range(60)], dtype=np.int64)


def convert_sequence(arrays):
    features = frame_features(arrays)
    slots = resample_slots(arrays["timestamps_ms"])
    result = np.zeros((60, 149), dtype="<f4")
    real = slots >= 0
    result[real] = features[slots[real]]
    return result, slots


def validate_features(features):
    if features.shape != (60, 149) or features.dtype != np.dtype("<f4") or not np.isfinite(features).all():
        raise ValueError("Expected finite (60,149) float32 features.")
    flags = features[:, 144:149]
    if not np.isin(flags, [0, 1]).all():
        raise ValueError("Presence/inference/real-frame flags must be binary.")
    real = features[:, 148] == 1
    inference = features[:, 147] == 1
    if np.any(features[~real] != 0) or np.any(np.diff(real.astype(int)) > 0):
        raise ValueError("Padding must be zero-filled and occur only at the end.")
    if np.any(flags[:, :3][~inference] != 0):
        raise ValueError("Failed inference cannot mark groups present.")
    for start, end, key in ((0, 63, "left_hand_present"), (63, 126, "right_hand_present"), (126, 144, "pose_present")):
        absent = features[:, MASK_COLUMNS[key]] == 0
        if np.any(features[absent, start:end] != 0):
            raise ValueError(f"Absent {key} coordinates must be zero-filled.")


def transform_sequence(source):
    validate_features(source)
    output = source.copy()
    counts = dict(real_frames=int(source[:,148].sum()),transformed_frames=0,
        missing_pose_fallback=0,invalid_scale_fallback=0,overflow_fallback=0,
        padding_frames=int((source[:,148] == 0).sum()))
    for index,frame in enumerate(source):
        if frame[148] == 0:
            continue
        if frame[146] == 0:
            counts["missing_pose_fallback"] += 1
            continue
        shoulders = frame[126:132].reshape(2,3)[:,:2].astype(np.float64)
        origin = shoulders.mean(axis=0)
        scale = float(np.linalg.norm(shoulders[0]-shoulders[1]))
        if not np.isfinite(scale) or scale <= MIN_SCALE or not np.isfinite(origin).all():
            counts["invalid_scale_fallback"] += 1
            continue
        candidate = frame.copy()
        valid = True
        for start,end,flag in GROUPS:
            if frame[flag] == 0:
                continue
            points = frame[start:end].reshape(-1,3)
            xy = (points[:,:2].astype(np.float64)-origin)/scale
            if not np.isfinite(xy).all() or np.any(np.abs(xy) > np.finfo(np.float32).max):
                valid = False
                break
            candidate[start:end].reshape(-1,3)[:,:2] = xy.astype(np.float32)
        if valid:
            output[index] = candidate
            counts["transformed_frames"] += 1
        else:
            counts["overflow_fallback"] += 1
    validate_transform(source,output)
    counts["fallback_frames"] = counts["real_frames"]-counts["transformed_frames"]
    return output,counts


def validate_transform(source,output):
    validate_features(output)
    unchanged = Z_COLUMNS+list(range(144,149))
    np.testing.assert_array_equal(source[:,unchanged].copy().view(np.uint32),output[:,unchanged].copy().view(np.uint32))
    for start,end,flag in GROUPS:
        absent = source[:,flag] == 0
        np.testing.assert_array_equal(source[absent,start:end].copy().view(np.uint32),output[absent,start:end].copy().view(np.uint32))
    padding = source[:,148] == 0
    np.testing.assert_array_equal(source[padding].view(np.uint32),output[padding].view(np.uint32))


def preprocess(arrays):
    """Expose three actual preprocessing stages; guard shape/mask trust boundaries."""
    count = len(arrays["timestamps_ms"])
    inference = arrays["inference_ok"]
    if inference.shape != (count,) or inference.dtype != np.bool_:
        raise ValueError("Expected Boolean inference mask")
    for group,n in (("left_hand",21),("right_hand",21),("pose",33)):
        coordinates = arrays[group+"_landmarks"];mask = arrays[group+"_present"]
        if coordinates.shape != (count,n,3) or coordinates.dtype != np.float32 or not np.isfinite(coordinates).all():
            raise ValueError("Invalid raw "+group+" coordinates")
        if mask.shape != (count,) or mask.dtype != np.bool_ or np.any(mask & ~inference) or np.any(coordinates[~mask] != 0):
            raise ValueError("Invalid raw "+group+" mask/zero fill")
    pre = frame_features(arrays)
    identity,slots = convert_sequence(arrays)
    final,counts = transform_sequence(identity)
    return dict(pre_resampling=pre,pre_normalization=identity,final=final,source_slots=slots,fallback_counts=counts)
