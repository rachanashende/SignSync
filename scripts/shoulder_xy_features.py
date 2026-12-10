"""PROVISIONAL shoulder XY v1: pointwise transform; no training or file writes."""

import numpy as np

from prepare_gru_dataset import validate_features

VERSION = "ASL_CITIZEN_40_SHOULDER_XY_v1-PROVISIONAL"
MIN_SCALE = .001
GROUPS = ((0,63,144),(63,126,145),(126,144,146))
Z_COLUMNS = list(range(2,144,3))


def configuration():
    return dict(representation_version=VERSION,status="PROVISIONAL; JS_PARITY_NOT_VERIFIED",
        shape=[60,149],dtype="float32",xy_indices=[[i,i+1] for i in range(0,144,3)],
        z_indices=Z_COLUMNS,flag_indices=list(range(144,149)),
        shoulders_xy=[[126,127],[129,130]],minimum_scale=MIN_SCALE,
        origin="(left_shoulder.xy + right_shoulder.xy) / 2",
        scale="Euclidean shoulder distance in existing image-normalized XY; not metric 3D",
        arithmetic="float64 reference/XY arithmetic, then float32 storage; only XY written",
        transform="(present_point.xy - origin) / scale",
        fallback="Identity XY for the whole real frame if pose absent, scale <= .001, nonfinite computed reference, or transformed XY cannot fit float32. Count each reason. Nonfinite source arrays are rejected.",
        group_validity="Original group flag; zero-valued coordinates alone never determine presence",
        unchanged="Z, all flags, absent blocks and padding bit-identical; no mirroring, clipping or learned statistics",
        temporal="Pointwise on the existing 60 selected/padded frames; commutes with unchanged source-slot selection",
        integration="New numerical semantics despite same shape. Existing identity checkpoints and extension contract are not replaced. Member 3 must implement and verify parity before deployment.")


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
