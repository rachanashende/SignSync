"""Compare preprocess() with private fixtures. Prints errors only, no landmarks."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'preprocessing'))
from preprocess import preprocess

TOL = 1e-5


def load_raw(path):
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    # Only pose points 11-16 are stored; put them back in a 33-point layout
    pose = np.zeros((len(arrays["inference_ok"]), 33, 3), dtype=np.float32)
    pose[:, arrays["pose_indices"]] = arrays["pose_upper_landmarks"]
    arrays["pose_landmarks"] = pose
    return arrays


root = Path(sys.argv[1])
cases = sorted(p for p in root.glob("case_*") if p.is_dir())
passed = 0
for case in cases:
    result = preprocess(load_raw(case / "raw_landmarks_minimal.npz"))
    ok = True
    report = []
    for name, got in result.items():
        want = np.load(case / (name + ".npy"), allow_pickle=False)
        if got.shape != want.shape:
            ok = False
            report.append(f"{name}: shape {got.shape} != {want.shape}")
        elif name == "source_slots":
            wrong = int((got != want).sum())
            ok = ok and wrong == 0
            report.append(f"slots wrong={wrong}")
        else:
            error = np.abs(got.astype(np.float64) - want)
            close = np.allclose(got, want, rtol=TOL, atol=TOL)
            flags_same = np.array_equal(got[:, 144:], want[:, 144:])
            ok = ok and close and flags_same
            report.append(f"{name}: max_err={error.max():.2e} flags_ok={flags_same}")
            if not close:
                where = np.unravel_index(error.argmax(), error.shape)
                report.append(f"worst (frame, feature)={tuple(map(int, where))}")
    passed += ok
    print(case.name, "PASS" if ok else "FAIL", "|", "; ".join(report))
print(f"{passed}/{len(cases)} cases passed")
