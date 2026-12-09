# Interfaces

Based on the model owner's handoff `final_20261204_55a1` (representation `ASL_CITIZEN_40_SHOULDER_XY_v1-PROVISIONAL`).
Status values: **Verified** means checked on this machine as described. **PROVISIONAL** means assumed and not yet checked.

| Item | Definition | Status |
|---|---|---|
| Features 0-62 / 63-125 | Left hand / right hand, 21 points x XYZ | Verified: 10 ASL Citizen samples + 3 webcam takes pass the contract checks (docs/DATA_CHECK.md) |
| Features 126-143 | Pose points 11-16 x XYZ | Verified, as above |
| Flags 144-148 | Left, right, pose present; inference ok; real frame | Verified, as above |
| Missing hand / pose | Absent group: coordinates 0 and flag 0. Never infer absence from zero coordinates | Verified on real data |
| Sampling | 60 slots over the whole take, earlier frame wins ties, short takes zero-padded at the end | Verified: same frames as the training export on 10/10 samples, and same as reference in unit tests |
| Normalization | Shoulder-relative XY, applied once, identity fallback without usable pose | Verified: Python and JS both bitwise equal to the reference on 10/10 samples |
| Webcam frame rate | 34-43 frames per 3 s take (about 11-14 FPS), so webcam takes are always padded, never resampled | Measured on 3 takes; effect on accuracy PROVISIONAL |
| Model input | float32 `[batch,60,149]`, input name `landmarks` | Verified 7 Dec 2026: loaded in Node with the extension's TF.js 4.22.0; signature `landmarks:0` [-1,60,149] |
| Model output | float32 `[batch,40]`, node `Identity:0`, uncalibrated softmax (not logits) | Verified 7 Dec 2026 in Node: 15 outputs, 40 values each, sum 1 within 1e-5. 8 Dec 2026: on the 8 private webcam fixtures, TF.js output within 2.68e-7 of the cached Python softmax, top-1 same 8/8. Chrome not yet tested |
| Model files | `extension/restricted_model/`: model.json, group1-shard1of3.bin to group1-shard3of3.bin, labels.json (about 9.98 MiB). Frozen isolated-word baseline. Git-ignored; never committed and excluded from the submission package | Received locally 7 Dec 2026; sha256 and sizes match the model owner's manifest. Redistribution still not cleared, so the files stay on this computer |
| Labels | labels.json `index_to_class`, 40 classes, sha256 `3c319a51...5329c` | Verified in the handoff package; the harness checks the hash |
| Recorder flow | 2 s countdown, 3 s take, one result per take | In code (recorder.js) |
| Take rejection | Recorder rejects a take with hands in fewer than 1/3 of raw frames | In code; threshold PROVISIONAL |
| Caption decision | `captionForTake`: no hands, then model, then `captionFor` (top probability >= threshold) | Shared by the recorder and tools/replay_takes.js |
| Confidence threshold | 0.60 (`CAPTION_THRESHOLD`, extension/lib/segment_caption.js; used by the recorder, replay_takes.js and run_part_b.js) | 0.60 is an experimental demo threshold, not calibrated or validated (the model owner's wording), chosen from 41 takes from one signer (8 Dec 2026); previously 0.70. Softmax confidence alone does not separate right from wrong captions, and no better confidence rule (for example top-1 minus top-2 probability) has been validated. |
| Recorder to Meet | `chrome.storage.local` key `caption: {text, at}`; the overlay shows only when `enabled` is true | In code; end-to-end shown working with test captions |

## Open items
- Written clearance for sharing the model: still pending (until then the weights stay local; `tools/build_submission.py` refuses them)
- Real model loading in Chrome (WebGL and CPU). Fixture parity in Node passed 8 Dec 2026 (docs/TEST_RESULTS.md); intended-label match on those fixtures 0/8, with the intended labels unverified
- Threshold and hand-share tuning with more signers (one-signer sweep done 8 Dec 2026)
- Effect of the webcam frame rate (about 40 real slots per take) on accuracy
- The recorder uses a fixed 2 s countdown and 3 s take
- No trained idle class, so any take with hands produces some prediction
