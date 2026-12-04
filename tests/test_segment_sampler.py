import sys
from pathlib import Path

import numpy as np
import pytest

from segment_sampler import resample_slots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / "handoff" / "isolated_word_v1" / "final_20261204_55a1"))
import reference_preprocessing as ref


@pytest.mark.parametrize("count", [1, 37, 58, 59, 60, 61, 300])
def test_matches_reference(count):
    gaps = np.random.default_rng(count).integers(1, 120, size=count)
    times = np.cumsum(gaps, dtype=np.int64)
    np.testing.assert_array_equal(resample_slots(times), ref.resample_slots(times))


def test_tie_picks_earlier_frame():
    times = np.array([0, 9, 11] + list(range(20, 591, 10)), dtype=np.int64)
    assert resample_slots(times)[1] == 1


@pytest.mark.parametrize("bad", [[], [0, 0], [2, 1], [-1, 2], [0, 2**60]])
def test_rejects_bad_timestamps(bad):
    with pytest.raises(ValueError):
        resample_slots(np.array(bad, dtype=np.int64))