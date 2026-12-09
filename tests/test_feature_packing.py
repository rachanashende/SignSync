from pathlib import Path

import numpy as np
import pytest

HANDOFF = Path(__file__).resolve().parents[1] / "handoff" / "isolated_word_v1" / "final_20261204_55a1"
if not (HANDOFF / "reference_preprocessing.py").exists():
    pytest.skip("needs the model owner's private handoff/isolated_word_v1/final_20261204_55a1/ "
                "(reference_preprocessing.py); not in a fresh clone", allow_module_level=True)

from feature_packing import pack_features
from test_segment_sampler import ref


def test_matches_reference():
    rng = np.random.default_rng(1)
    n = 10
    arrays = {"frame_indices": np.arange(n), "inference_ok": np.ones(n, dtype=bool)}
    arrays["inference_ok"][2] = False
    for name, points in (("left_hand", 21), ("right_hand", 21), ("pose", 33)):
        arrays[name + "_landmarks"] = rng.random((n, points, 3), dtype=np.float32)
        arrays[name + "_present"] = rng.random(n) > 0.3
    np.testing.assert_array_equal(pack_features(arrays), ref.frame_features(arrays))
