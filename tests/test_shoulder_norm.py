from pathlib import Path

import numpy as np
import pytest

HANDOFF = Path(__file__).resolve().parents[1] / "handoff" / "isolated_word_v1" / "final_20261204_55a1"
if not (HANDOFF / "reference_preprocessing.py").exists():
    pytest.skip("needs the model owner's private handoff/isolated_word_v1/final_20261204_55a1/ "
                "(reference_preprocessing.py); not in a fresh clone", allow_module_level=True)

from shoulder_norm import normalize_shoulders
from test_segment_sampler import ref
from test_reference import raw


def test_matches_reference():
    arrays = raw(5)
    rng = np.random.default_rng(2)
    for name in ("left_hand", "right_hand", "pose"):
        arrays[name + "_landmarks"] = rng.random(arrays[name + "_landmarks"].shape, dtype=np.float32)
    # frame 1: no pose. frame 2: shoulders on top of each other
    arrays["pose_present"][1] = False
    arrays["pose_landmarks"][1] = 0
    arrays["pose_landmarks"][2, 12] = arrays["pose_landmarks"][2, 11]
    stages = ref.preprocess(arrays)
    result = normalize_shoulders(stages["pre_normalization"])
    np.testing.assert_array_equal(result, stages["final"])
