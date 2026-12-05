# SignSync

Real-time American Sign Language (ASL) captioning for video conferencing using MediaPipe and deep learning.
College mini project, BMS Institute of Technology and Management, CSE, 2026-27.

**Status: work in progress.** Capture, preprocessing and the Google Meet caption box work. The trained model is not yet integrated, so captions are clearly labelled test messages.
The scope is experimental isolated-word recognition, not sentence translation.

## Pipeline

Webcam -> MediaPipe Holistic -> 149 features per frame -> 60-slot sampling -> shoulder normalization
-> model (pending) -> caption logic -> caption box in Google Meet (on the user's own screen)

## Team

| Name | Area |
|---|---|
| Rachana Shende | Validation, preprocessing, recorder page, integration, documentation |
| Luzain Sara Mansoor | Dataset, landmark extraction, model training and conversion |
| Vaishnavi H | Extension foundation, testing and datasets |

Guide: Dr. Swetha M S

## Setup (Windows PowerShell)

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

The extension needs these local files, which are not in Git:

| Location | Content |
|---|---|
| extension/vendor/mediapipe/ | vision_bundle.mjs and wasm/ from @mediapipe/tasks-vision 1.3.0 |
| extension/vendor/tfjs/ | tf.min.js from @tensorflow/tfjs 4.22.0 |
| extension/models/ | holistic_landmarker.task |
| extension/restricted_model/ | Model files, only once sharing is cleared |

Then open chrome://extensions, enable Developer mode, and Load unpacked: the extension folder.
Open Google Meet, enable SignSync, and open chrome-extension://<ID>/recorder/recorder.html.

## Tests

Some Python tests compare against the model owner's handoff/ folder, which must be present locally.

    python -m pytest
    node --test js/segment_caption.test.js

The private fixture checks (tools/check_fixtures.py, js/check_fixtures.js) need team-only data.

## Results so far

| Check | Result |
|---|---|
| Python preprocessing vs 8 real webcam fixtures | 8/8, zero error |
| JavaScript preprocessing vs the same fixtures | 8/8, zero error |
| Live MediaPipe, single run | 120 frames in 10.1 s (about 11.9 FPS) |
| 3 s take, single run | 43 frames (about 14 FPS) |
| 3 s take with Google Meet open, single run | 23 frames (about 7.7 FPS) |
| Test captions shown in Google Meet | Working |

The 15 FPS and 350 ms figures in the proposal are targets. Preprocessing parity does not measure recognition accuracy.

## Privacy

Landmark extraction and preprocessing run on the device. Network behaviour still needs to be verified in testing.
Fixtures, recorded samples and model weights must never be committed.

## Note on older modules

validation.py, sequence_buffer.py, prediction_filter.py and their JavaScript ports were built for an
earlier rolling 4-second design. The current pipeline is preprocess.py and js/preprocess.js.
