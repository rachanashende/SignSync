"""Convert private fixtures to JSON for the JavaScript check. Output is PRIVATE."""
import json
import sys
from pathlib import Path

import numpy as np

from check_fixtures_common import load_raw

root, out = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
repo = Path(__file__).resolve().parents[1]
if out == repo or repo in out.parents:
    sys.exit("Refusing to write private data inside the repository")
out.mkdir(parents=True, exist_ok=True)
cases = sorted(p for p in root.glob("case_*") if p.is_dir())
for case in cases:
    raw = {k: v.tolist() for k, v in load_raw(case / "raw_landmarks_minimal.npz").items()}
    expected = {
        name: np.load(case / (name + ".npy"), allow_pickle=False).ravel().tolist()
        for name in ("pre_resampling", "source_slots", "pre_normalization", "final")
    }
    (out / (case.name + ".json")).write_text(json.dumps({"raw": raw, "expected": expected}))
print(f"Exported {len(cases)} cases")
