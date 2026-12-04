import numpy as np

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
