# SignSync test results

**Status (8 Dec 2026): offline model checks, fixture parity and static privacy check recorded. Threshold sweep and Chrome results not recorded yet.**

| Item | Status |
|---|---|
| Model | Frozen isolated-word baseline, 40 words; not retrained or changed here |
| Fixture parity (8 private webcam cases) | Passed: Python and JS preprocessing bitwise equal; TF.js softmax within 2.68e-7 of the cached Python output; top-1 same 8/8 |
| Intended-label match on those fixtures | 0/8. The intended labels are the signer's own and were not independently verified |
| Model licensing / redistribution clearance | Pending |
| Weights and fixtures in the submission | Excluded. `python tools/build_submission.py` builds from the commit and fails on weights, labels copies, .npy/.npz, handoff/, data/, trainer/ or private zips; 8 Dec at c3c5a6a: 54 files, 154,353 bytes, passed |
| Threshold sweep, Chrome functional / performance / runtime privacy | Not run yet |

> **Model and submission scope.** The model is the frozen isolated-word baseline (`final_20261204_55a1`, 40 ASL Citizen words, contract `ASL_CITIZEN_40_SHOULDER_XY_v1-PROVISIONAL`) from the model owner. Its files (model.json, group1-shard1of3.bin to group1-shard3of3.bin, labels.json) are kept only on the tester's computer in the git-ignored `extension/restricted_model/` folder, because redistribution of the trained model is not cleared. **The submission package excludes the weights**: they are not in Git, any repository archive or any release. A package built with `git archive` contains none of them (checked 7 Dec 2026). Anyone running the extension needs the files from the model owner directly.
Case IDs and pass criteria are defined in `docs/TEST_PLAN.md`; per-take data comes from the recorder's threshold CSV and console lines, summarized here.

Rules:
- Enter only numbers measured on the device listed below, and mark each result Pass, Fail or Not run.
- Keep failed and unexpected results; never delete a row because it failed.
- Write "Not run" with a reason rather than leaving a cell that looks measured.
- Criteria marked PROVISIONAL in the plan stay marked here.

Offline real-data checks (contract, sampling and normalization parity) are in `docs/DATA_CHECK.md`.

## Environment

| Item | Value |
|---|---|
| Date(s) | 7 Dec 2026 (offline checks) |
| Laptop model / CPU / RAM | HP Envy x360 14-fc0xxx / Intel Core Ultra 7 155U / 31.4 GB |
| Windows version | Windows 11 Home Single Language, build 26300 |
| Chrome version | |
| Camera | |
| Extension commit (`git rev-parse --short HEAD`) | |
| Model files present (yes/no; model.json sha256) | yes; `1d961f48a8d24e0c4afa8c0dd9507b509b9d3e406394b7f629825266f100d20c` |
| TF.js backend in Chrome (webgl / cpu) | |
| Signers (count; no names needed) | |

## Offline checks

| Check | Command | Result |
|---|---|---|
| Python tests | `python -m pytest tests` | Pass, 15/15 (7 Dec) |
| JavaScript tests | `node --test tests/segment_caption.test.js tests/replay.test.js tests/run_part_b.test.js` | Pass, 19/19 (7 Dec, Node v24.17.0) |
| Real-sample contract check | `python tools/inspect_samples.py` | |
| Part B runbook | `bash tools/run_part_b.sh` | Pass, all checks (7 Dec) |
| Clean clone, README steps, no handoff/, vendor files or weights (8 Dec, c3c5a6a, Python venv numpy 2.4.6 / pytest 9.2.0, Node v24.17.0) | `python -m pytest tests`; README `node --test` line | **Fail.** Python: 3 collection errors (test_segment_sampler, test_shoulder_norm, test_feature_packing need `handoff/.../reference_preprocessing.py`) stop the run. JS: 4 pass, 6 fail with ENOENT on `handoff/.../labels.json` (replay.test.js, run_part_b.test.js) |
| Clean clone re-check after adding skip guards (8 Dec, f8ccb70, same setup) | same commands | **Pass.** Python: 3 passed, 3 skipped (reason: needs private `handoff/.../reference_preprocessing.py`). JS: 19 tests, 8 passed, 11 skipped (reason: needs private `handoff/.../labels.json`, and for run_part_b also `extension/vendor/tfjs/tf.min.js`), 0 failed |

Part B runbook output (real model only):

| Item | Value |
|---|---|
| Files and sha256 match the model owner's export manifest | Pass: model.json (542,366 B), 3 shards (4,194,304 / 4,194,304 / 1,531,440 B) and labels.json (2,559 B) match `verification/MODEL_AND_TASK_SHA256.csv`. `holistic_landmarker.task` (13,683,609 B) also matches |
| labels.json hash matches the contract | Pass: `3c319a51...5329c`; `index_to_class` (40 names) agrees with `class_to_index`, as `model_contract.json` requires (`label_order: labels.json:index_to_class`) |
| Input / output signature | Pass: input `landmarks:0` float32 [-1, 60, 149]; output `Identity:0` float32 [-1, 40] |
| Output is a 40-class softmax on every take | Pass: 15 outputs (14 takes + 1 all-zero input), all finite, in [0, 1], sum to 1 within 1e-5 |
| Takes replayed | 14 (10 dataset samples + 4 recorder entries, of which 3 unique webcam takes) |
| Top-1 equals expected label (by split: train / val / test / webcam) | 8/14: train 1/2, val 1/5, test 2/3, webcam 4/4 (all webcam takes are "hello") |
| Captions at threshold 0.70 | 3 words shown: book (94%, correct), clothes (86%, correct), tomorrow (72%, wrong; expected "who"). 11 "Unsure" |
| Top-1 probabilities (sorted) | 0.336, 0.359, 0.368, 0.400, 0.446, 0.506, 0.506, 0.551, 0.622, 0.663, 0.680, 0.717, 0.861, 0.944 |

Too few takes to state accuracy; train-split samples were seen in training. The model owner's recorded figures (not measured here): TRAIN 85.29%, VAL 55.84%, held-out 47.17%.

Webcam takes vs dataset samples (step 5; no logic changed):

| Group | Takes | Real slots (of 60) | Top-1 correct | Probability of the expected sign | Captions shown |
|---|---|---|---|---|---|
| Dataset samples | 10 | 26-60 (6 fill 60) | 4/10 | 0.001-0.944, median 0.14 | 3 (2 correct, 1 wrong) |
| Dataset samples with 60 slots | 6 | 60 | 3/6 | 0.001-0.944 | 2 (both correct) |
| Dataset samples under 60 slots | 4 | 26, 33, 47, 59 | 1/4 (59-slot "help") | 0.013-0.680 | 1 (wrong) |
| Webcam takes (one sign, "hello") | 4 entries, 3 unique | 34-43 | 4/4 | 0.506-0.663 | 0 (all below 0.70) |

Webcam predictions do not look worse than the dataset samples: "hello" is top-1 every time. But every webcam take is padded (34-43 real slots) and its confidence (0.51-0.66) never reaches the 0.70 threshold. Among dataset samples, 3 of 4 padded takes were wrong, against 3 of 6 full takes. With one webcam sign and four padded dataset samples this is a hint to test, not a finding.

### Fixture parity: Member 3 webcam package (8 Dec)

Package `member3_private_transfer_20261204.zip` (team-only; kept in the git-ignored `handoff/` folder, never committed). 8 cases, 761 source frames, 25 padding slots in total. Model, labels, feature mapping, normalization and sampling were not changed.

| Check | Result |
|---|---|
| 67 payload files vs `PRIVATE_TRANSFER_MANIFEST.csv` (SHA-256 and bytes) | Pass: 67/67, none missing, none extra |
| Her `verify_package.py verify` (run with `python -I -B`) | Pass: 8 cases, `preprocessing_bitwise_parity: true`, `probabilities_labels_valid: true` |
| Her `labels.json` vs `extension/restricted_model/labels.json` | Byte-identical (`3c319a51...5329c`) |
| `python tools/check_fixtures.py` | Pass, 8/8 |
| `node tools/check_fixtures.js` (cases converted to `case_*.json` in `handoff/`) | Pass, 8/8 |
| TF.js model (Node, CPU backend) on JS `preprocess()` output vs her cached `softmax.npy` and `expected.json` | Top-1 same 8/8; max absolute error 2.68e-7 over all cases (her own Python re-run error: 2.09e-7) |

Aggregate (per-case results are kept only in a git-ignored private file, as the package's terms allow aggregate results only):

| Measure | Result |
|---|---|
| Cases passing all checks | 8/8 |
| Pipeline stages (`pre_resampling`, sampling slots, `pre_normalization`, `final`) | Identical in Python and JS for all 8: max error 0, flags exact, 0 wrong slots |
| Softmax, TF.js vs cached Python, max abs error over all cases | 2.7e-7 (top-1 same 8/8) |
| Predicted word = signer's intended label | 0/8 (4 normal, 4 diagnostic cases); intended labels unverified, so this is a recognition limitation, not a parity failure |

## Chrome smoke test

| Step | Result | Notes |
|---|---|---|
| S1 Extension loads without errors | | |
| S2 Caption box appears in Meet | Pass (8 Dec 2026, Chrome, tester's laptop) | Captions enabled with the popup toggle during a live Meet call; the overlay appeared showing "Waiting for ASL recognition model..." (the expected idle text) before the first take. Switching captions off again was not reported in this session |
| S3 Recorder reaches "Ready." | | |
| S4 Only packaged files requested on load | | |
| S5 0 requests outside `chrome-extension:`, `blob:`, `data:` | Pass (8 Dec 2026, Chrome, tester's laptop) | Filter `-scheme:chrome-extension -scheme:blob -scheme:data`: 0 / 16 requests shown, 0.0 kB transferred; all 16 requests were chrome-extension, blob or data. Scope: recorder page only, during page load and one take; does not cover the Meet tab, the popup, the service worker or a long session |
| S6 Take kept, caption shown in recorder (frames N) | Pass (8 Dec 2026) | HELLO take with Meet running: recorder showed "Caption: hello (67%)". N = 20 frames, hands in 11 (about 6-7 FPS) |
| S7 Same caption in the Meet caption box | Pass (8 Dec 2026) | Meet overlay showed "hello (67%)", the same as the recorder. Meet and the recorder tab used the webcam at the same time with no camera error. Second observation: a HELLO take in Meet gave "hello (62%)" from 14 frames (hands in 7), close to the 0.60 threshold |
| S8 Still 0 outside requests after the take | Pass (8 Dec 2026) | Same recording as S5, which covered page load and one "hello" take (8 frames, hands in 6, result "Unsure"): still 0 / 16. Same scope as S5 |
| S9 Extension storage holds only `enabled`, `caption` | | |
| S10 No console errors | | |

## Functional cases

| ID | Case | Takes | Correct | Wrong | Unsure | No hands | Rejected | Error | Result | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 | Basic flow | | | | | | | | | |
| F2 | No hand visible | | | | | | | | | |
| F3 | No signer present | | | | | | | | | |
| F4 | Wrong sign | | | | | | | | | |
| F5 | Sign outside the 40 classes | | | | | | | | | |
| F6 | Camera permission denied | | | | | | | | | |
| F7 | Repeated takes | | | | | | | | | |
| F8 | Rapid takes | | | | | | | | | |
| F9 | Long session (duration, takes, memory start/end, numTensors) | | | | | | | | | |
| F10 | Tab switch (a) countdown, (b) take | | | | | | | | | |
| F11 | Caption box off / Meet closed | | | | | | | | | |
| F12 | Model files missing | | | | | | | | | |

## Condition cases

Baseline per signer (even light, plain wall, eye level, about 1 m):

| Signer | Takes | Rejected | Median hand share | Correct | Wrong | Unsure | Correct rate |
|---|---|---|---|---|---|---|---|
| A | | | | | | | |
| B | | | | | | | |
| C | | | | | | | |

Conditions (one row per variant and signer):

| ID | Variant | Signer | Takes | Rejected | Median hand share | Correct | Wrong | Unsure | Correct rate | Change vs baseline (points) | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | Bright even light | | | | | | | | | | |
| C1 | Dim | | | | | | | | | | |
| C1 | Backlit | | | | | | | | | | |
| C2 | Eye level | | | | | | | | | | |
| C2 | From below | | | | | | | | | | |
| C2 | From the side | | | | | | | | | | |
| C3 | 0.5 m | | | | | | | | | | |
| C3 | 1 m | | | | | | | | | | |
| C3 | 2 m | | | | | | | | | | |
| C4 | Signer comparison (see baseline table) | | | | | | | | | | |
| C5 | Plain wall | | | | | | | | | | |
| C5 | Busy background | | | | | | | | | | |

## Threshold and hand-share settings

Only change a value with evidence from real model outputs. Keep the old value in the table.

| Setting | Old value | New value | Evidence (takes, outcome counts before/after) |
|---|---|---|---|
| Confidence threshold (`CAPTION_THRESHOLD` in segment_caption.js) | 0.70 (PROVISIONAL) | 0.60: **an experimental demo threshold, not calibrated or validated (the model owner's wording), chosen from 41 takes from one signer** | Sweep below, 8 Dec 2026. Correct takes captioned right: 0/24 at 0.70, 4/24 at 0.60. Wrong-word captions on correct takes: 1/24 at 0.70, 3/24 at 0.60. Wrong_sign and idle captions: 0 at both |
| Take gate, hand share (`takeGate`) | 1/3 of frames (PROVISIONAL) | unchanged | An extra 0.50 hand-share gate was tried in the sweep and not adopted (removes 3 of 4 correct captions at 0.60) |

### Threshold sweep

Protocol: TEST_PLAN.md, "Threshold sweep protocol". Measured 8 Dec 2026, one signer, recorder in Chrome (WebGL), file `signsync-threshold-1796744719395.csv` (kept local, not committed). 41 takes: 24 correct, 8 wrong_sign, 9 idle. Status counts at record time (threshold 0.70): 36 unsure, 1 caption, 4 no-hands. Command: `python tools/threshold_report.py <csv> --min-hand-share 0.5`.

No hand gate:

| Threshold | Correct captioned right | Correct shown Unsure | Correct captioned with wrong word | Wrong-sign captioned | Idle captioned |
|---|---|---|---|---|---|
| 0.30 | 4/24 | 6/24 | 14/24 | 7/8 | 5/9 |
| 0.35 | 4/24 | 8/24 | 12/24 | 6/8 | 3/9 |
| 0.40 | 4/24 | 8/24 | 12/24 | 5/8 | 2/9 |
| 0.45 | 4/24 | 11/24 | 9/24 | 4/8 | 2/9 |
| 0.50 | 4/24 | 14/24 | 6/24 | 2/8 | 1/9 |
| 0.55 | 4/24 | 16/24 | 4/24 | 0/8 | 1/9 |
| **0.60 (experimental demo threshold)** | **4/24** | **17/24** | **3/24** | **0/8** | **0/9** |
| 0.65 | 1/24 | 21/24 | 2/24 | 0/8 | 0/9 |
| 0.70 (previous provisional value) | 0/24 | 23/24 | 1/24 | 0/8 | 0/9 |
| 0.75 | 0/24 | 24/24 | 0/24 | 0/8 | 0/9 |
| 0.80 | 0/24 | 24/24 | 0/24 | 0/8 | 0/9 |
| 0.85 | 0/24 | 24/24 | 0/24 | 0/8 | 0/9 |
| 0.90 | 0/24 | 24/24 | 0/24 | 0/8 | 0/9 |

With hand_frame_share >= 0.50:

| Threshold | Correct captioned right | Correct shown Unsure | Correct captioned with wrong word | Wrong-sign captioned | Idle captioned |
|---|---|---|---|---|---|
| 0.30 | 1/24 | 9/24 | 14/24 | 4/8 | 0/9 |
| 0.35 | 1/24 | 11/24 | 12/24 | 4/8 | 0/9 |
| 0.40 | 1/24 | 11/24 | 12/24 | 3/8 | 0/9 |
| 0.45 | 1/24 | 14/24 | 9/24 | 3/8 | 0/9 |
| 0.50 | 1/24 | 17/24 | 6/24 | 2/8 | 0/9 |
| 0.55 | 1/24 | 19/24 | 4/24 | 0/8 | 0/9 |
| 0.60 | 1/24 | 20/24 | 3/24 | 0/8 | 0/9 |
| 0.65 | 0/24 | 22/24 | 2/24 | 0/8 | 0/9 |
| 0.70 | 0/24 | 23/24 | 1/24 | 0/8 | 0/9 |
| 0.75-0.90 | 0/24 | 24/24 | 0/24 | 0/8 | 0/9 |

Reading the tables:
- At 0.60 the 4 correct captions are all HELLO. The 3 wrong-word captions are TODAY shown as "clothes" (0.745), GOOD as "help" (0.661) and GOOD as "before" (0.602). At 0.70 only the "clothes" caption remains.
- The 0.50 hand gate removes 3 of the 4 correct HELLO captions (their hand shares were 0.35-0.42) and does not reduce wrong-word captions at 0.60. It is not adopted.
- Wrong_sign and some idle takes were recorded at a low frame rate (see Performance), so their false-caption counts are not representative.

Per-sign top-1 on the 24 correct takes (any confidence): HELLO 4/4, TODAY 1/4, FAMILY 0/8, GOOD 0/4, BAD 0/4. Total 5/24.

| Date | Signer(s) | Takes (correct / wrong_sign / idle) | Hand gates tried | Report output |
|---|---|---|---|---|
| 8 Dec 2026 | 1 | 24 / 8 / 9 | none, 0.50 | Tables above |

## Performance

| ID | Metric | Meet closed: median / p95 (n) | Meet open: median / p95 (n) | Target | Met? |
|---|---|---|---|---|---|
| P1 | Capture FPS | | | 15 FPS (proposal) | |
| P2 | MediaPipe ms per frame | | | none | |
| P3 | Inference ms per take, Node CPU (runbook) | model median 20.70 / p95 25.81 (14 takes × 30 runs); model load 186.2 ms; cold first inference 101.2 ms | n/a | none | n/a |
| P3 | Inference ms per take, Chrome (cold first call separately) | | | none | |
| P4 | Preprocessing ms per take | Node: shoulder normalization median 0.087 / p95 0.212 (10 takes); pack and sample not timed (inputs were already sampled); Chrome: | | none | |
| P5 | End-to-end latency: take end to caption stored | | | 350 ms (proposal) | |
| P5 | Caption stored to shown in Meet | | | | |
| P6 | Recorder tab CPU % / memory MB | | | none | |

Time the user waits per result (2 s countdown + 3 s take + P5): 

Chrome model run by backend (from the recorder's `[SignSync timing]` lines; open `recorder.html?backend=webgl` or `?backend=cpu`):

Threshold-sweep session, 8 Dec 2026, one signer: values read by the tester from the recorder console (ranges, not median / p95; the CSV holds no timings):

- Model load: 46.9 ms (WebGL)
- First (cold) inference: 985 ms
- Steady model inference: 108-145 ms per take on WebGL
- MediaPipe: median 66-89 ms per frame at normal speed
- Capture: 10-14 FPS at normal speed
- **Caveat:** the wrong_sign takes and some idle takes ran at 4.7-5 FPS (14-15 real frames per 3 s take, MediaPipe about 200 ms per frame). Those takes are not representative of normal speed, for timing or for the sweep's false-caption counts.

| Item | WebGL | CPU |
|---|---|---|
| Backend reported in the console | webgl (8 Dec) | |
| Model load ms | 46.9 (8 Dec, one load) | |
| First (cold) inference ms | 985 (8 Dec, one take) | |
| model_ms median / p95 (n) | range 108-145 (8 Dec; median / p95 not computed) | |
| take_end_to_caption_stored_ms median / p95 (n) | | |
| num_tensors first take / last take | | |
| Errors or warnings in the console | | |
| Signs tried and captions shown | | |

## Privacy verification

| ID | Check | Result | Evidence (screenshot or command output file) | Date |
|---|---|---|---|---|
| V1 | Static code check | Pass (static only; see below) | `git grep` over committed `extension/` at commit c3c5a6a | 8 Dec 2026 |
| V2 | Recorder page network: 0 outside requests | Pass: 0 / 16 requests outside chrome-extension, blob and data; 0.0 kB transferred. Scope: recorder page only, during page load and one take; does not cover the Meet tab, the popup, the service worker or a long session | Chrome DevTools Network tab, filter `-scheme:chrome-extension -scheme:blob -scheme:data`, recording during load and one take (tester's observation; no screenshot committed) | 8 Dec 2026 |
| V3 | Service worker network: 0 requests | | | |
| V4 | Meet tab: no request initiated by content.js | | | |
| V5 | Stored data: only `enabled`, `caption` | | | |
| V6 | Files on disk: only user-requested landmark JSON | | | |
| V7 | Manifest permissions and CSP | Pass (static only): `storage`, `activeTab`, host `https://meet.google.com/*`; CSP `script-src 'self' 'wasm-unsafe-eval'` | `extension/manifest.json:6-10` | 8 Dec 2026 |

### V1 static evidence (8 Dec 2026, commit c3c5a6a)

Searched the committed `extension/` code for `fetch(`, `XMLHttpRequest`, `WebSocket`, `sendBeacon`, `EventSource`, `RTCPeerConnection`, `postMessage`, `sendMessage`, `importScripts`, `http(s)://`, and for `chrome.storage`, `localStorage`, `sessionStorage`, `indexedDB`, `caches`, File System Access, downloads, `MediaRecorder`, canvas capture.

Network (all loads are packaged extension files):

| File:line | Call | Target |
|---|---|---|
| extension/recorder/recorder.js:213 | `fetch` | `chrome.runtime.getURL('restricted_model/labels.json')` |
| extension/recorder/recorder.js:214 | `tf.loadGraphModel` | `chrome.runtime.getURL('restricted_model/model.json')` (shards resolved next to it) |
| extension/recorder/recorder.js:181 | `FilesetResolver.forVisionTasks` | `chrome.runtime.getURL('vendor/mediapipe/wasm')` |
| extension/recorder/recorder.js:183 | `modelAssetPath` | `chrome.runtime.getURL('models/holistic_landmarker.task')` |
| extension/recorder/recorder.html:33, recorder.js:2 | script / module imports | `../vendor/tfjs/tf.min.js`, `../vendor/mediapipe/vision_bundle.mjs` (packaged) |
| extension/manifest.json:7, :20 | only URLs in the code | `https://meet.google.com/*` (host permission and content-script match; no request is made to it) |

No `XMLHttpRequest`, `WebSocket`, `sendBeacon`, `EventSource`, `RTCPeerConnection`, `postMessage` or `sendMessage` in committed code.

Storage (frames are never stored: no `MediaRecorder`, canvas `toDataURL`/`toBlob`/`getImageData`; camera.js only shows the stream):

| File:line | What is stored | Where | When |
|---|---|---|---|
| background/service-worker.js:6, popup/popup.js:39 | `enabled` (true/false) | `chrome.storage.local` | always |
| recorder/recorder.js:198, :269 | `caption: {text, at}` | `chrome.storage.local` | after each take |
| recorder/recorder.js:105-106 | threshold CSV: take type, labels, top-1, confidence, hand share (no landmarks) | Downloads, user click on **Save threshold CSV** | opt-in |
| recorder/recorder.js:169-170 | preprocessed features of kept takes (60x149 landmark features each) | Downloads, user click on **Save file** | opt-in |
| recorder/recorder.js:49, :73-74 | raw landmark JSON per take (hands, 6 pose points, flags, relative times) | `data/raw_takes/` via the folder the user picks; checkbox off by default | opt-in |

**Save file and the opt-in raw export are the only places landmarks can be written; both are local and both are user-triggered.** So landmarks can be stored, but only locally, and only by the two explicit recorder actions above, besides the threshold CSV (which holds no landmarks). No `localStorage`, `sessionStorage`, `indexedDB` or Cache API use.

Limits of this check: static only. It covers committed code, not the vendored TF.js and MediaPipe bundles (not in Git). The CSP does not set `connect-src`, so it would not block a request by itself. V2-V6 (DevTools network and storage in Chrome) are still to be run.

## Failures and unexpected results

| Case | What happened | Likely cause | Follow-up |
|---|---|---|---|
| Model load in the extension (8 Dec 2026) | Chrome: "Model not available: tf.setBackend is not a function" with `?backend=webgl`; every take `no-model`. Reproduced in headless Edge 158 (Chromium): `tf.min.js` throws `EvalError` (CSP blocks `unsafe-eval`) and leaves `tf` as an empty object (0 keys), with or without `?backend=` | The TF.js 4.22.0 bundle (full build, 513 exports under Node) assigns `regeneratorRuntime` in strict mode and falls back to `Function(...)`, which the extension CSP blocks | Fixed: `extension/lib/tf_preload.js` declares the global before `tf.min.js`; setBackend guarded. Headless Edge 158 after the fix: model loaded on webgl in 59.5 / 76.6 ms (`?backend=webgl` / default) and on cpu in 71.8 ms; one fixture case run in the page on webgl matched the cached softmax within 3.0e-8. Fake camera, so live takes were `no-hands`; a take with real hands in Chrome is still to be run |

## Limitations observed

Start from the known limitations in `docs/TEST_PLAN.md` and add what testing showed.

- **Low frame rate with Meet open (8 Dec 2026):** with a live Meet call and the recorder sharing the webcam, a 3 s HELLO take had 20 frames (hands in 11), about 6-7 FPS, against 10-14 FPS without Meet in the threshold session. Two HELLO takes in Meet were captioned correctly: 67% (20 frames, hands in 11) and 62% (14 frames, hands in 7). The second is only 0.02 above the 0.60 threshold, so under Meet a correct HELLO can easily drop to "Unsure". These are two takes; takes at about 5 FPS in the threshold session were not representative. Fewer frames means more padding in the 60 slots and fewer frames with hands.
- **Lower still with DevTools open (8 Dec 2026):** during the network check, with DevTools recording on the recorder tab, a 3 s "hello" take had only 8 frames (hands in 6), about 2-3 FPS, and the result was "Unsure". Timing and recognition results should not be measured with DevTools open.
- **Threshold and confidence:** 0.60 is an experimental demo threshold, not calibrated or validated (the model owner's wording), chosen from 41 takes from one signer. Softmax confidence alone does not separate right from wrong captions, and no better confidence rule (for example top-1 minus top-2 probability) has been validated.
- **Possible mirror/handedness difference (reported, not verified):** the model owner reports that her earlier webcam trials used a mirrored preview. A mirror or handedness difference between her trials and our recorder is therefore a possible cause of the poor FAMILY, GOOD and BAD results on our webcam. We have not tested this.
- **The model owner's own webcam test is not ours:** her latest experimental webcam test was run and reported by her. It is not part of our measured results, and none of the numbers in this file come from it.

## Future work

Future work (not integrated; the frozen baseline stays): a newer experimental word model (the model owner reports 88.31% development validation accuracy; independent webcam accuracy is not established, and it uses a different preprocessing contract), fingerspelling for B, M, S, I and T, and continuous sentence recognition. All of these depend on the model owner and on licensing clearance.
