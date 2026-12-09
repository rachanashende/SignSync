"""Check real 60x149 samples against the feature contract (Part A1).

Reads:
  - .npy arrays plus manifest.json from the model owner's integration samples
  - recorder JSON files ([{label, features}], features = 60*149 floats)

Prints one line per sample and a summary. Never writes or uploads data.

    python tools/inspect_samples.py data/integration_samples data/samples
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "preprocessing"))
from segment_sampler import resample_slots  # noqa: E402
from shoulder_norm import normalize_shoulders  # noqa: E402

HANDOFF = ROOT / "handoff" / "isolated_word_v1" / "final_20261204_55a1"
sys.path.insert(0, str(HANDOFF))
try:
    import reference_preprocessing as ref  # noqa: E402
except ImportError:
    ref = None

SLOTS, FEATURES = 60, 149
GROUPS = {"left": (0, 63, 144), "right": (63, 126, 145), "pose": (126, 144, 146)}


def load(paths):
    """Yield (name, array, manifest entry or None)."""
    for root in map(Path, paths):
        manifest = {}
        if (root / "manifest.json").exists():
            for s in json.loads((root / "manifest.json").read_text())["samples"]:
                manifest[s["array_file"]] = s
        for f in sorted(root.glob("*.npy")):
            yield f.name, np.load(f, allow_pickle=False), manifest.get(f.name)
        for f in sorted(root.glob("*.json")):
            if f.name == "manifest.json":
                continue
            for i, s in enumerate(json.loads(f.read_text())):
                arr = np.asarray(s["features"], dtype=np.float32)
                if arr.size == SLOTS * FEATURES:
                    arr = arr.reshape(SLOTS, FEATURES)
                yield f"{f.stem}#{i}:{s['label']}", arr, None


def shoulder_state(x):
    """'normalized', 'raw' or 'mixed', from shoulder midpoint and width on pose frames."""
    rows = x[(x[:, 148] == 1) & (x[:, 146] == 1)]
    if len(rows) == 0:
        return "no-pose", None, None
    left, right = rows[:, 126:128].astype(np.float64), rows[:, 129:131].astype(np.float64)
    mid = np.abs((left + right) / 2).max(axis=1)
    width = np.linalg.norm(left - right, axis=1)
    normalized = (mid < 1e-4) & (np.abs(width - 1) < 1e-4)
    state = "normalized" if normalized.all() else "raw" if not normalized.any() else "mixed"
    return state, float(np.median(mid)), float(np.median(width))


def contract_errors(x):
    errs = []
    if x.shape != (SLOTS, FEATURES):
        return [f"shape {x.shape}"]
    if x.dtype != np.float32:
        errs.append(f"dtype {x.dtype}")
    if not np.isfinite(x).all():
        errs.append("NaN/Inf present")
    flags = x[:, 144:149]
    if not np.isin(flags, [0, 1]).all():
        errs.append("non-binary flags")
    real = x[:, 148] == 1
    if np.any(x[~real] != 0):
        errs.append("padding row not all zero")
    if np.any(np.diff(real.astype(int)) > 0):
        errs.append("padding not only at the end")
    if np.any(flags[x[:, 147] == 0, :3] != 0):
        errs.append("group present on failed-inference frame")
    for name, (a, b, flag) in GROUPS.items():
        absent = x[:, flag] == 0
        if np.any(x[absent, a:b] != 0):
            errs.append(f"absent {name} block not zero-filled")
        present = (x[:, flag] == 1)
        if np.any(np.all(x[present, a:b] == 0, axis=1)):
            errs.append(f"{name} flagged present but all-zero")
    if ref is not None and not errs:
        try:
            ref.validate_features(x.astype("<f4"))
        except ValueError as e:
            errs.append(f"reference validator: {e}")
    return errs


def rebuild_timestamps(count, fps, rounding):
    t = [rounding(i * 1000.0 / fps) for i in range(count)]
    for i in range(1, count):  # repaired strictly increasing, as the contract says
        if t[i] <= t[i - 1]:
            t[i] = t[i - 1] + 1
    return np.asarray(t, dtype=np.int64)


def sampling_check(entry):
    """Does our resample_slots pick the same source frames as the training export?"""
    expected = [i for i in entry["source_frame_indices"] if i >= 0]
    roundings = {"half-up": lambda v: int(np.floor(v + 0.5)), "python-round": round}
    for name, rounding in roundings.items():
        times = rebuild_timestamps(entry["original_frame_count"], entry["source_fps"], rounding)
        ours = [int(i) for i in resample_slots(times) if i >= 0]
        stamps_ok = [int(times[i]) for i in ours] == [int(t) for t in entry["source_timestamps_ms"]][: len(ours)]
        if ours == expected and stamps_ok:
            return f"match ({name})"
    return "MISMATCH"


def main(paths):
    rows = []
    for name, x, entry in load(paths):
        errs = contract_errors(x)
        if x.shape != (SLOTS, FEATURES):
            rows.append(dict(name=name, errs=errs))
            continue
        real = x[:, 148] == 1
        r = dict(
            name=name, errs=errs,
            real=int(real.sum()), pad=int((~real).sum()),
            nan=float(np.isnan(x).mean()),
            zero=float((x == 0).mean()),
            zero_real=float((x[real, :144] == 0).mean()) if real.any() else float("nan"),
            infer=int(x[real, 147].sum()),
            left=int(x[real, 144].sum()), right=int(x[real, 145].sum()),
            anyhand=int(((x[real, 144] == 1) | (x[real, 145] == 1)).sum()),
            pose=int(x[real, 146].sum()),
        )
        r["state"], r["mid"], r["width"] = shoulder_state(x)
        if r["state"] == "raw" and not errs:
            ours = normalize_shoulders(x)
            r["norm"] = "n/a"
            if ref is not None:
                theirs, _ = ref.transform_sequence(x.astype("<f4"))
                same = np.array_equal(ours.view(np.uint32), theirs.view(np.uint32))
                r["norm"] = "bitwise = reference" if same else \
                    f"DIFFERS max {np.abs(ours - theirs).max():.3g}"
            r["state_after"] = shoulder_state(ours)[0]
        if entry is not None:
            r["sampling"] = sampling_check(entry)
            r["frames"] = entry["original_frame_count"]
            r["fps"] = entry["source_fps"]
        rows.append(r)

    hdr = "| sample | real/pad | src frames @fps | NaN | zero (all / real coords) | infer ok | L / R / any hand | pose | shoulders | errors |"
    print(hdr)
    print("|" + "---|" * 10)
    for r in rows:
        if "real" not in r:
            print(f"| {r['name']} | - | - | - | - | - | - | - | - | {'; '.join(r['errs'])} |")
            continue
        src = f"{r['frames']} @ {r['fps']:.2f}" if "frames" in r else "-"
        sh = r["state"] if r["mid"] is None else f"{r['state']} (mid {r['mid']:.3f}, width {r['width']:.3f})"
        print(f"| {r['name']} | {r['real']}/{r['pad']} | {src} | {r['nan']:.0%} | "
              f"{r['zero']:.1%} / {r['zero_real']:.1%} | {r['infer']}/{r['real']} | "
              f"{r['left']} / {r['right']} / {r['anyhand']} | {r['pose']} | {sh} | "
              f"{'; '.join(r['errs']) or 'none'} |")
    print()
    for r in rows:
        extra = []
        if "sampling" in r:
            extra.append(f"sampling vs export: {r['sampling']}")
        if "norm" in r:
            extra.append(f"normalize_shoulders: {r['norm']} -> {r['state_after']}")
        if extra:
            print(f"- {r['name']}: " + "; ".join(extra))
    ok = sum(1 for r in rows if not r["errs"])
    print(f"\n{ok}/{len(rows)} samples pass the contract checks "
          f"(reference validator {'used' if ref else 'NOT available'}).")


if __name__ == "__main__":
    main(sys.argv[1:] or [ROOT / "data" / "integration_samples", ROOT / "data" / "samples"])
