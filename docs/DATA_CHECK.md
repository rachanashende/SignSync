# Real-data check (Part A1/A2), 6 Dec 2026

Reproduce with `python tools/inspect_samples.py` (needs the git-ignored `data/` folder and the local `handoff/` package).
All numbers below come from that run and from `node tools/replay_takes.js`. The data itself is not in Git.

## Data used

| Set | Source | Takes | Stage stored |
|---|---|---|---|
| ASL Citizen integration samples | Model owner, manifest `contract_version` `asl-extension-149-v0.1-PROVISIONAL`, copied from `feature/ml-development:results/integration_samples/PROVISIONAL_v1/` | 10 (one each: before, book, chair, clothes, computer, drink, go, help, who, yes) | 60 selected slots, **before** shoulder normalization |
| Recorder webcam takes | `data/samples/*.json` from `recorder.html` | 4 entries, **3 unique** (the first take appears in both save files) | final, **after** shoulder normalization |

## Results

| Check | Result |
|---|---|
| Shape / dtype | 14/14 are (60, 149) float32 |
| NaN / Inf | 0% in every sample |
| Contract checks (binary flags, zero-filled padding only at the end, absent blocks zero, no group present on failed inference) | 14/14 pass, including the model owner's `reference_preprocessing.validate_features` |
| Failed-inference frames (147 = 0) | none in any sample |
| Real frames (148 = 1) | ASL Citizen: 26-60 (4 of 10 shorter than 60, padded 1-34 rows). Webcam: 34-43 per 3 s take (17-26 padded rows) |
| Zero share, all values | ASL Citizen 21.9-80.3%; webcam 76.5-77.0% |
| Zero share, coordinates of real frames | ASL Citizen 21.0-69.8%; webcam 60.5-69.2%. Explained by absent hand blocks (each hand is 63 of 144 coordinate columns, 43.75%), not by missing values |
| Missing-hand convention | Absent group = all its coordinates 0 and its flag 0. No present group is all-zero. Matches FEATURE_CONTRACT.md |
| Left hand never present | 4 of 10 ASL Citizen samples (before, drink, who, yes) and all 3 webcam takes: right hand only |
| Pose missing | 1 frame in 5 of 10 ASL Citizen samples; those frames keep identity XY (reference counts `missing_pose_fallback = 1`) |
| Hand share (real frames with either hand) | ASL Citizen 40-85% (lowest: who 40%, drink 45%). Webcam 42%, 58%, 62% |
| Shoulder state | ASL Citizen: raw image XY (median shoulder width 0.18-0.39). Webcam: normalized (midpoint 0.000, width 1.000) |
| Python `normalize_shoulders` vs reference `transform_sequence` | 10/10 bitwise identical |
| JS `normalizeShoulders` (extension) vs reference | 10/10 bitwise identical |

## A2: sampling matches the training export

Each ASL Citizen sample lists the source frames and timestamps its export picked. I rebuilt the source timestamps as `round(i * 1000 / fps)`, repaired to strictly increasing, as the manifest describes. `segment_sampler.resample_slots` then picked **the same source frames and the same timestamps in 10/10 samples**.

Rounding half-up reproduced 9 samples. Python's `round` (half-to-even) reproduced the tenth (computer, 29.97 fps). The difference is in my reconstruction of the offline timestamps, not in the sampler: the sampler consumes whatever timestamps it is given.

The sampler also matches the reference `resample_slots` in the unit tests (`tests/test_segment_sampler.py`). **No difference found, so no fix is proposed.**

## Things that need attention (not changed)

1. **Webcam takes never reach 60 frames.** The recorder delivers 34-43 frames per 3 s take, about 11-14 FPS. So webcam takes are always zero-padded and never resampled. Most training clips (24-30 fps, 1.1-3.4 s) have 60 or more frames and are compressed to 60 slots. A sign therefore covers about 40 slots from the webcam but 60 slots in training. The contract allows this ("short clips retain cadence; long clips compress time"), but its effect on accuracy is **untested**. Check it once the model is available, before tuning the threshold.
2. **The integration samples are pre-normalization.** They carry the older `v0.1` tag and raw image XY. They must go through `normalizeShoulders` exactly once before the model. The replay harness detects this and does it.
3. **Hand share is low even in good samples.** One correctly exported training sample has hands in only 40% of frames, and the webcam takes have 42-62%. The recorder already rejects takes under 1/3 hand frames (counted on raw frames). A stricter hand-share gate would reject real signs. Any change to it is **PROVISIONAL** until it is checked against real model outputs (Part B4).
4. **Duplicate webcam take.** The recorder's Save writes every take of the session, so a second save repeats earlier takes. De-duplicate before counting results.
