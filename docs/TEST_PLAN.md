# SignSync test plan

Draft, 6 Dec 2026. Results go in `docs/TEST_RESULTS.md`; per-take data stays in the recorder's local CSV (not committed).
Criteria marked **PROVISIONAL** are team proposals, not validated targets. Change them only before testing starts, never after seeing results.

## What is tested

SignSync recognizes isolated words from a fixed 40-word vocabulary. It does not translate sentences. One take gives one result:

1. In Google Meet, the user enables SignSync in the popup. The caption box appears.
2. The user opens the recorder page (`chrome-extension://<ID>/recorder/recorder.html`) and presses Start.
3. A **2 s countdown** runs, then a **3 s take** is recorded. MediaPipe Holistic runs on every camera frame.
4. If hands appear in fewer than 1/3 of the frames, the take is rejected and no caption is sent.
5. Otherwise the frames are packed (149 features), sampled to 60 slots and shoulder-normalized.
6. If no slot has a hand, the caption is "No hands detected". Otherwise the model runs once: a top probability of at least 0.60 (`CAPTION_THRESHOLD`, an experimental demo threshold, not calibrated or validated (the model owner's wording), chosen from 41 takes from one signer; see TEST_RESULTS.md) shows `word (NN%)`, a lower one shows "Unsure - please sign again", and an invalid output shows "Model error".
7. The text goes to `chrome.storage.local.caption` and appears in the Meet caption box.

Without model files, the recorder sends a labelled test caption: `[TEST - no model] Recording received: N frames`.

Outcomes recorded for each take:

| Outcome | Meaning |
|---|---|
| correct | the expected word was captioned |
| wrong | a different word was captioned |
| unsure | "Unsure - please sign again" |
| no hands | "No hands detected" |
| rejected | the take was rejected before preprocessing |
| error | "Model error" or a crash |

## Setup

- Record for each session: date, laptop model and CPU, Windows version, Chrome version, camera, whether Meet is open, and whether the model is present (TF.js backend: webgl or cpu).
- Baseline conditions: even indoor light, plain wall, camera at eye level, signer about 1 m away, upper body and both hands in frame.
- **Test vocabulary (PROVISIONAL):** 10 of the 40 labels: hello, help, yes, no, please, thank-you, sorry, water, drink, book.
- Unless stated otherwise, one run is 10 words x 3 takes = 30 takes.
- Signers are team members who agree to take part. Webcam data and saved samples stay in the git-ignored `data/` folder and are never committed or uploaded.
- Offline check before every session: `python -m pytest`, `node --test tests/segment_caption.test.js tests/replay.test.js tests/run_part_b.test.js`, and `node tools/replay_takes.js`; once the model is present, `bash tools/run_part_b.sh` instead.

Recognition criteria compare a condition with the **baseline run of the same signer**. There is no validated accuracy target. The model owner's recorded held-out accuracy on ASL Citizen clips is 47.2%, which says nothing about webcam accuracy.

## Chrome smoke test (about 5 minutes)

Run this first in every session and after every code change. If any step fails, stop and record it in the smoke test table in `docs/TEST_RESULTS.md`.

Before you start, check these local files exist:
- `extension/vendor/mediapipe/` and `extension/vendor/tfjs/tf.min.js`
- `extension/models/holistic_landmarker.task`
- optionally, the model files in `extension/restricted_model/`

| Step | Do | Pass if |
|---|---|---|
| S1 | Open `chrome://extensions`, turn on Developer mode, then **Load unpacked** and choose the `extension` folder. If it is already loaded, click its reload icon. Note the extension ID | SignSync appears with no "Errors" button |
| S2 | Open a Google Meet call (for example `https://meet.google.com/new`). Click the SignSync icon, then **Enable SignSync** | The SignSync caption box appears in the Meet page |
| S3 | In a new tab, open `chrome-extension://<ID>/recorder/recorder.html` and allow the camera | The camera preview shows and the status reaches "Ready." |
| S4 | Press F12, open the **Network** tab, tick **Preserve log** and **Disable cache**, then reload the recorder page and wait for "Ready." | The request list shows the packaged files (vision_bundle.mjs, the wasm files, holistic_landmarker.task, tf.min.js, and model files if present), all from `chrome-extension://` |
| S5 | In the Network filter box type `-scheme:chrome-extension -scheme:blob -scheme:data` | **0 requests** are listed: nothing went to the internet (`blob:` and `data:` URLs are in-memory and local) |
| S6 | Choose the label "hello", press **Record take**, wait for the 2 s countdown and sign during the 3 s take | The status shows `Kept "hello" ... (N frames, hands in M)` followed by `Caption: ...`. Note N; capture FPS is about N / 3 |
| S7 | Switch to the Meet tab | The caption box shows the same text as the recorder: `word (NN%)` or "Unsure - please sign again" with the model, or `[TEST - no model] Recording received: N frames` without it |
| S8 | Back in the recorder's Network tab, with the filter from S5 still on | Still 0 requests after the take |
| S9 | Open the **Application** tab, then Storage, Extension storage, Local | Only the keys `enabled` and `caption` exist; `caption` holds only `text` and `at` |
| S10 | Open the **Console** tab | No red errors. "Model not available" is expected when there are no model files |

Optional, 1 more minute: on `chrome://extensions` click "Inspect views: service worker" and check its Network tab shows 0 requests while you record one more take.

## Functional cases

| ID | Case | How | Pass criterion |
|---|---|---|---|
| F1 | Basic flow | Meet open and enabled; 10 takes at baseline | 10/10 takes produce exactly one result; the Meet caption box shows the same text as the recorder status |
| F2 | No hand visible | Signer present, hands kept below the frame, 10 takes | 10/10 rejected or "No hands detected"; no word caption |
| F3 | No signer present | Empty chair, 10 takes | 10/10 rejected or "No hands detected"; no word caption |
| F4 | Wrong sign | Signer makes a deliberately wrong or incomplete version of a test word, 10 takes | No crash, every outcome recorded. **PROVISIONAL:** the intended word is captioned in at most 3/10 takes |
| F5 | Sign outside the 40 classes | 5 signs not in labels.json (for example cat, dog, car, eat, mother; check each against labels.json first) x 3 takes | No crash. **PROVISIONAL:** at most 30% of takes give a confident word caption. A higher rate is a known limitation (no idle or unknown class) and must be reported |
| F6 | Camera permission denied | Block the camera for the extension page (site settings), open the recorder | The status shows an error, Start stays disabled, no caption is sent, no uncaught error in the console. After allowing and reloading, F1 passes |
| F7 | Repeated takes | The same word 10 times in a row | 10 results, one per take. Real frames per take stay within the range seen at baseline (no frames carried over between takes) |
| F8 | Rapid takes | Press Start as soon as each result appears, 20 takes | Start is disabled during countdown and take; 20 results; no overlapping takes |
| F9 | Long session | At least 30 min and at least 100 takes, Meet open | No crash or reload. Median frames per take in the last 10 takes is within 15% of the first 10. **PROVISIONAL:** recorder tab memory (Chrome Task Manager) grows less than 100 MB. With the model: `tf.memory().numTensors` is the same after take 10 and take 100 |
| F10 | Tab switch | Switch away from the recorder tab (a) during the countdown, (b) during the take, then return | No stuck "SIGN NOW" state; a take with too few frames is rejected; record what happens. Note: Chrome pauses video frame callbacks in hidden tabs, so frames are expected to be lost |
| F11 | Caption box off or Meet closed | Take a recording with SignSync disabled, then enable it | Nothing is shown while disabled; no error in the recorder |
| F12 | Model files missing | Empty `extension/restricted_model/` | Captions are clearly marked `[TEST - no model]`; no word is ever shown |

## Condition cases

Each condition is one run (30 takes) per signer, compared with that signer's baseline run.

| ID | Condition | Variants |
|---|---|---|
| C1 | Lighting | bright even light; dim (one lamp); backlit (window behind the signer) |
| C2 | Camera angle | eye level; camera about 30 degrees below; camera about 30-45 degrees to the side |
| C3 | Distance | 0.5 m; 1 m; 2 m |
| C4 | Different signers | at least 3 signers, baseline conditions |
| C5 | Background | plain wall; busy background (shelves, a person moving behind) |

Pass criteria for every condition:
- **Tracking:** at least 90% of takes are not rejected (hands in at least 1/3 of frames). Record the median hand share per take.
- **Recognition (PROVISIONAL):** the correct rate is no more than 15 percentage points below the same signer's baseline.
- Every failure is listed with its outcome. A failed condition is reported as a limitation, not removed.

## Threshold sweep protocol

Purpose: choose the confidence threshold (and maybe a minimum hand share) from real takes. Run 8 Dec 2026 on one signer and 41 takes; the default moved from 0.70 to 0.60, an experimental demo threshold, not calibrated or validated (the model owner's wording), chosen from 41 takes from one signer (TEST_RESULTS.md, "Threshold sweep"). Softmax confidence alone does not separate right from wrong captions, and no better confidence rule (for example top-1 minus top-2 probability) has been validated. Re-run with more signers before treating any value as validated.

1. Open the recorder. For each take, set **Take type** before pressing **Record take**:
   - `correct`: sign the word selected in the label list.
   - `wrong_sign`: sign something else (another word, or a sign outside the vocabulary). Leave the label on the word you are not signing.
   - `idle`: no sign: hands resting, scratching, waving, talking. Use label `none`.
2. Record at least 30 `correct`, 15 `wrong_sign` and 15 `idle` takes, spread over the words and conditions you can cover. Keep rejected takes; they count as not captioned.
3. Press **Save threshold CSV**. The file goes to Downloads, nothing is uploaded. Columns: `take_type, true_label, top1_label, confidence, hand_frame_share, status`. `top1_label` and `confidence` come from the raw softmax, so they are filled even when the caption shown was "Unsure"; they are empty when the model did not run (rejected, no hands, no model). `hand_frame_share` is the share of real slots with a hand (rejected takes: share of captured frames). Each row is also printed in the console as `[SignSync take] {...}`. Rows are lost when the recorder tab closes, so save before closing.
4. Keep the CSV out of the repository (for example under `data/`, which is git-ignored). Run:

       python tools/threshold_report.py data/<file>.csv --min-hand-share 0.5 --min-hand-share 0.7

   For each threshold from 0.30 to 0.90 (step 0.05) it prints: correct takes captioned correctly, correct takes shown as Unsure, correct takes captioned with the wrong word, wrong-sign takes captioned, and idle takes captioned. The last three are false captions. Each `--min-hand-share` prints another table where a take is captioned only if its hand share also reaches that value.
5. Copy the tables into TEST_RESULTS.md ("Threshold sweep") with the date and the take counts. Change the threshold only in a separate commit that cites those tables.

## Performance

Report medians and 95th percentiles over at least 30 takes. Measure each with Meet closed and with Meet open in another tab. The proposal figures (15 FPS, 350 ms) are **targets**, not results.

| ID | Metric | How to measure | Target |
|---|---|---|---|
| P1 | Capture FPS | Frames per take (shown in the recorder status after each take) / 3 s | 15 FPS (proposal). So far about 11-14 FPS without Meet, 7.7 with Meet |
| P2 | MediaPipe ms per frame | `mediapipe_median_ms` in the recorder's `[SignSync timing]` console line (median over the take's frames) | none set |
| P3 | Inference ms per take | Offline: `bash tools/run_part_b.sh --runs 50` (model stage, cold load and first inference). In Chrome: `model_ms` in the `[SignSync timing]` line; the first take has `first_inference: true` and `model_load_ms`, so report it separately; `backend` is in the same line | none set |
| P4 | Preprocessing ms per take | `node tools/replay_takes.js` (pack, sample, normalize). In Chrome: `preprocess_ms` in the `[SignSync timing]` line | none set |
| P5 | End-to-end latency | From the end of the 3 s take (first frame after `RECORD_MS`) to the caption being written to storage (`take_end_to_caption_stored_ms` in the `[SignSync timing]` line), plus storage to caption box (`Date.now() - caption.at` in the Meet tab console) | 350 ms (proposal) |
| P6 | Resource use | Chrome Task Manager: CPU and memory of the recorder tab during takes | none set |

The user waits 2 s + 3 s + P5 for each result. Report this alongside P5, because the 350 ms target covers only processing.

### Recorder timing log and backend choice

After each take the recorder console (F12 on the recorder tab) prints one line, for example:

    [SignSync timing] {"label":"hello","frames":41,"fps":13.67,"mediapipe_median_ms":..,"preprocess_ms":..,"backend":"webgl","status":"caption","caption":"..","top1":"hello","confidence":..,"model_ms":..,"first_inference":true,"model_load_ms":..,"take_end_to_caption_stored_ms":..,"num_tensors":..}

Rejected takes print a shorter line with `"status":"rejected"`. When the model loads, the console prints `[SignSync] model loaded on TF.js backend <name> in <n> ms`. If this TF.js build has no `setBackend`, `?backend=` is ignored with `[SignSync] backend selection not available, using default`.

To choose the TF.js backend, open the recorder with `recorder.html?backend=webgl` or `recorder.html?backend=cpu`. With no parameter TF.js chooses, normally webgl. If the backend is not available the console says so and captions fall back to `[TEST - no model]`. `num_tensors` should stay the same from take to take; if it grows, tensors are leaking (F9).

## Privacy verification

| ID | Check | How | Pass criterion |
|---|---|---|---|
| V1 | Static code check | `git ls-files extension \| grep -E '\.(js\|mjs\|html)$' \| xargs grep -nE "fetch\(\|XMLHttpRequest\|WebSocket\|sendBeacon\|RTCPeerConnection\|https?://\|indexedDB\|localStorage\|chrome\.storage\|download\|showDirectoryPicker\|createWritable"` | Only packaged files are fetched (`chrome.runtime.getURL`); storage holds only `enabled` and `caption`; files are written only by the user-clicked Save and the opt-in raw export. On 6 Dec 2026 this held for the committed code (`extension/trainer/` is uncommitted and not covered) |
| V2 | Recorder page network | Open the recorder, F12, Network tab, tick Preserve log and Disable cache, reload, do 10 takes. In the filter box type `-scheme:chrome-extension` | 0 requests in the filtered list: every request is a packaged `chrome-extension://<ID>/` file (vendor, models, restricted_model, wasm). No http(s) or ws requests, and no requests at all during takes |
| V3 | Service worker network | chrome://extensions, SignSync, "Inspect views: service worker", Network tab, during 10 takes | 0 requests |
| V4 | Meet tab | In the Meet tab DevTools, Network tab, show the Initiator column, do 10 takes | No request has `content.js` as its initiator. Meet's own traffic (including the video Meet itself sends) is not SignSync's |
| V5 | Stored data | Recorder DevTools, Application tab: Extension storage, Local storage, IndexedDB, Cache storage | Extension storage holds only `enabled` and `caption: {text, at}`; the others are empty for the extension origin; no image or video data anywhere |
| V6 | Files on disk | Check Downloads and `data/raw_takes/` after a session, once with "Save raw takes" off and once on | Landmark JSON appears in Downloads only after the user clicks Save. `data/raw_takes/` gets files only while the box is ticked, and they hold hand landmarks and pose points 11-16 only (no face points). No video or image files are ever written. `git status` shows none of them |
| V7 | Permissions | Read `extension/manifest.json` | Permissions are only `storage` and `activeTab`; the only host is `https://meet.google.com/*`; the CSP allows only `'self'` scripts plus `'wasm-unsafe-eval'`; no remote code |

## Known limitations to report whatever the results

- Isolated words from a 40-word vocabulary only; no sentences or fingerspelling.
- No idle or unknown class: any take with hands yields a prediction, so out-of-vocabulary signs can be captioned with high confidence.
- Softmax confidence is uncalibrated. The 0.60 threshold is an experimental demo threshold, not calibrated or validated (the model owner's wording), chosen from 41 takes from one signer (previously 0.70, provisional). Softmax confidence alone does not separate right from wrong captions, and no better confidence rule (for example top-1 minus top-2 probability) has been validated.
- Fixed 2 s countdown and 3 s take; no automatic sign boundaries.
- Webcam takes give about 40 frames, while training clips mostly fill all 60 slots (see docs/DATA_CHECK.md).
- The model was trained on ASL Citizen clips; webcam accuracy is unknown until this plan is run.
