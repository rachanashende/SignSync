# SignSync

Real-time American Sign Language (ASL) captioning for video conferencing using MediaPipe and deep learning.
College mini project, BMS Institute of Technology and Management, CSE, 2026-27.

**Status: work in progress.** Capture, preprocessing and the Google Meet caption box work. The recorder runs the frozen isolated-word baseline model (40 words, not retrained here) when its files are present locally. Its output has been checked in Node, not yet in Chrome. Without the files, captions are clearly labelled test messages.

**Model weights and private fixtures are not part of this repository or the submission package.** Licensing clearance for redistributing the trained model is still pending, so its files stay on team members' computers in the git-ignored `extension/restricted_model/` folder.
The scope is experimental isolated-word recognition, not sentence translation.

## Pipeline

Webcam -> MediaPipe Holistic -> 149 features per frame -> 60-slot sampling -> shoulder normalization
-> frozen baseline model (TF.js) -> caption logic -> caption box in Google Meet (on the user's own screen)

## Team

| Name | Area |
|---|---|
| Rachana Shende | Validation, preprocessing, recorder page, integration, documentation |
| Luzain Sara Mansoor | Dataset, landmark extraction, model training and conversion |
| Vaishnavi H | Extension foundation, testing and datasets |

Guide: Dr. Swetha M S

## Setup (Windows PowerShell)

Needs Python 3 and Node.js 18 or later (tested with Node 24.17.0); Node has no packages to install.

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

The extension needs these local files, which are not in Git:

| Location | Content |
|---|---|
| extension/vendor/mediapipe/ | vision_bundle.mjs and wasm/ from @mediapipe/tasks-vision 1.3.0 |
| extension/vendor/tfjs/ | tf.min.js from @tensorflow/tfjs 4.22.0 |
| extension/models/ | holistic_landmarker.task |
| extension/restricted_model/ | Frozen baseline model files from the model owner (local only, never committed or shipped) |

These files are not downloaded by any script; copy them from the named package versions (or from a team member).

Then open chrome://extensions, enable Developer mode, and Load unpacked: the extension folder.
Open Google Meet, enable SignSync in the popup, and open chrome-extension://<ID>/recorder/recorder.html (the ID is shown on chrome://extensions).
The popup's "Camera preview (no captions)" page only shows the camera; captions come from the recorder page.

## Tests

    python -m pytest tests
    node --test tests/segment_caption.test.js tests/replay.test.js tests/run_part_b.test.js

Tests that need the model owner's private `handoff/isolated_word_v1/final_20261204_55a1/` folder (reference preprocessing, labels.json) or the vendored TF.js skip with that reason when the files are missing. On a fresh clone (checked 8 Dec 2026, commit f8ccb70): Python 3 passed, 3 skipped; JS 8 passed, 11 skipped, 0 failed. With the private files present, all tests run.

With samples in the git-ignored data/ folder:

    python tools/inspect_samples.py      # contract checks on real samples (docs/DATA_CHECK.md)
    node tools/replay_takes.js           # replay takes through preprocessing, model and caption logic, with timings
    bash tools/run_part_b.sh             # once the model files are in extension/restricted_model/: checks files,
                                         # labels hash and softmax output, replays every take, prints latency

The private fixture checks (tools/check_fixtures.py, tools/check_fixtures.js) need team-only data.

    python tools/threshold_report.py data/<takes>.csv   # threshold sweep from the recorder's CSV (docs/TEST_PLAN.md)
    python tools/build_submission.py                    # submission zip from the committed tree, into dist/;
                                                        # fails if weights, fixtures or private data are in it

Demo script: docs/DEMO.md.

## Results so far

| Check | Result |
|---|---|
| Python preprocessing vs 8 real webcam fixtures | 8/8, zero error |
| JavaScript preprocessing vs the same fixtures | 8/8, zero error |
| TF.js model (Node) vs cached Python softmax on the same fixtures | 8/8 same top-1, max abs error 2.68e-7 |
| Fixture predictions vs the signer's intended label | 0/8 (intended labels not independently verified) |
| Live MediaPipe, single run | 120 frames in 10.1 s (about 11.9 FPS) |
| 3 s take, single run | 43 frames (about 14 FPS) |
| 3 s take with Google Meet open, single run | 23 frames (about 7.7 FPS) |
| Test captions shown in Google Meet | Working |

The 15 FPS and 350 ms figures in the proposal are targets. Parity shows the browser pipeline reproduces the Python reference; it does not measure recognition accuracy, which is limited. Threshold and Chrome results are in docs/TEST_RESULTS.md. The caption threshold of 0.60 is an experimental demo threshold, not calibrated or validated (the model owner's wording), chosen from 41 takes from one signer. Softmax confidence alone does not separate right from wrong captions, and no better confidence rule (for example top-1 minus top-2 probability) has been validated.

## Future work

Future work (not integrated; the frozen baseline stays): a newer experimental word model (the model owner reports 88.31% development validation accuracy; independent webcam accuracy is not established, and it uses a different preprocessing contract), fingerspelling for B, M, S, I and T, and continuous sentence recognition. All of these depend on the model owner and on licensing clearance.

## Privacy

Landmark extraction, preprocessing and inference run in the browser. A static check of the committed code (docs/TEST_RESULTS.md, V1) found network loads only of packaged extension files and no video or frame storage; landmarks are saved only locally and only when the user asks (recorder "Save file" and the opt-in raw take export). The runtime network check in Chrome is still to be done.

Landmarks can be written in only two places, both local and both triggered by the user: the recorder's **Save file** button (features of kept takes, to Downloads) and the opt-in **Save raw takes** export (to the `data/` folder the user picks). The threshold CSV holds no landmarks.
Fixtures, recorded samples and model weights must never be committed.
