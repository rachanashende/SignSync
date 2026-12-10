# SignSync 5-minute demo

For the live demo on Rachana's laptop only. The model weights stay on that laptop and are not shipped with the code. Any other computer runs the same demo, but shows clearly labelled test captions instead of model captions.

All results quoted here were measured on this laptop's webcam with one signer (Rachana), 8 Dec 2026, at a caption threshold of 0.60: an experimental demo threshold, not calibrated or validated (the model owner's wording), chosen from 41 takes from one signer (docs/TEST_RESULTS.md, "Threshold sweep").

## Which demo to run

**The live recognition part (model captions) runs only if we have written confirmation from the model owner that a local demo with the weights is allowed.** Without that confirmation, run the no-model demo below; it is the default.

**No-model demo (default):**
1. Extension toggle: open the SignSync popup and press **Enable Captions** / disable it again, and show the caption box appearing and disappearing in Meet.
2. Meet overlay: record a take in the recorder; the Meet caption box shows the clearly labelled `[TEST - no model]` caption.
3. "No hands detected": record a take with both hands down.
4. "Model not loaded" state: point at the recorder's red "Model not loaded - see console" warning and explain that the weights are not shipped.
5. Results tables: show the threshold sweep, fixture parity and Chrome/Meet results in docs/TEST_RESULTS.md, and say they were measured earlier, not live.

Everything below (the model files, HELLO/FAMILY steps) applies only to the live recognition demo.

## Before the session (about 10 minutes, do it the day before too)

1. Check the local files (none of these are in Git):
   - `extension/vendor/mediapipe/` (vision_bundle.mjs, wasm/), `extension/vendor/tfjs/tf.min.js`
   - `extension/models/holistic_landmarker.task`
   - `extension/restricted_model/` (model.json, 3 shards, labels.json)
2. `bash tools/run_part_b.sh` must end with "All checks passed".
3. Chrome: `chrome://extensions` -> Developer mode -> **Reload** SignSync. Note the extension ID.
4. Open two tabs: a Google Meet call (a test meeting with only yourself is fine) and `chrome-extension://<ID>/recorder/recorder.html`. Allow the camera when asked.
5. The recorder must say **"Ready."**. If it says "Model not loaded - see console" (red warning), go to the fallback section.
6. In the SignSync popup press **Enable Captions**.
7. Warm-up: record one HELLO take. The first inference is slow (985 ms measured); later ones take about 0.1 s.
8. Lighting from the front, plain background if possible, upper body and both shoulders in frame, about an arm's length from the camera. Close other heavy tabs: Meet lowers the frame rate, and takes recorded at about 5 FPS were not representative.
9. Keep the fallback ready: a terminal in the repo folder and docs/TEST_RESULTS.md open.

## What to show, from measured results

| Sign | Top-1 correct (correct takes) | Role in the demo |
|---|---|---|
| HELLO | 4/4, all 4 captioned correctly at 0.60 | The working sign. Show it first |
| TODAY | 1/4 top-1, 0/4 captioned correctly (one take was captioned "clothes") | Known failure |
| FAMILY | 0/8 | Known failure |
| GOOD | 0/4 (two takes were captioned "help" and "before") | Known failure |
| BAD | 0/4 | Known failure |

Across all 24 correct takes at 0.60: 4 captioned right (all HELLO), 17 shown as "Unsure", 3 captioned with the wrong word. No wrong_sign or idle take was captioned, but those were recorded at a low frame rate, so that count is not representative.

## Script (5 minutes)

**0:00-0:40 What it is.**
"SignSync shows captions for isolated ASL signs during a Google Meet call. It's a college mini project. The model is a frozen isolated-word baseline over 40 words, trained by our teammate Luzain: it recognises one sign per 3-second take, not sentences, and its accuracy is limited."

**0:40-1:30 Pipeline and privacy (point at the recorder page).**
"The webcam frames go to MediaPipe Holistic, running here in the browser. From each frame we keep only hand and shoulder landmarks, 149 numbers. A 3-second take becomes 60 time slots, normalized to the shoulders, and a TensorFlow.js model in the browser gives a probability for each of the 40 words. The caption reaches the Meet tab through the extension's local storage."
"Everything runs locally: no video, no images and no landmarks leave the browser. The model files load from the extension itself."

**1:30-2:15 HELLO, the sign that works.** Label **hello**, press **Record take**, wait for the countdown, sign HELLO during "SIGN NOW", point at the Meet caption: `hello (NN%)`.
"HELLO is the one sign that works reliably on my webcam: it was the top guess in 4 out of 4 test takes, and all 4 were captioned."
If time allows, sign it once more.

**2:15-3:15 A sign that fails, and why the threshold exists.** Label **family**, sign FAMILY. Expect "Unsure - please sign again" or a wrong word.
"Now FAMILY. On my webcam the model never got FAMILY right: 0 out of 8. GOOD and BAD were also 0 out of 4, and TODAY was the top guess once in 4 but never confident enough to caption."
"This is why there's a confidence threshold. The model always outputs some word, so we only show a caption when its top probability is at least 0.60, and otherwise say 'Unsure'. 0.60 is an experimental demo threshold, not calibrated or validated, chosen from 41 takes from one signer, me; at 0.70 not even HELLO got through. Softmax confidence alone doesn't separate right from wrong, and we haven't validated any better confidence rule. Showing 'Unsure' is better than a confident wrong caption, though at 0.60 a wrong word still gets through sometimes: in testing, 3 of 24 takes."
If it shows a wrong word instead of "Unsure", say: "That's a wrong caption: the confidence passed the threshold but the word is wrong. This is a frozen baseline, and that's its limit."

**3:15-3:45 No hands.** Label **none**, keep both hands down, press **Record take**. The caption shows "No hands detected".
"With no hands in view, the model isn't run at all, so there's no guess to show."

**3:45-4:30 Honest limits.**
"This is a frozen isolated-word baseline. Luzain reports about 47% accuracy on her held-out test data; we haven't measured accuracy ourselves on enough signers to give a number. On my webcam it works for HELLO and not for the other signs I tried. The webcam gives about 10-14 frames per second, the confidence is an uncalibrated softmax, and there is no trained 'no sign' class."
"What we did verify: our browser pipeline reproduces Luzain's Python preprocessing bit for bit on 8 webcam test cases, and the browser model's probabilities match hers to within 3 in 10 million. So the failures come from the model and data, not from our integration."

**4:30-5:00 Future work.**
"Luzain has a newer experimental word model; she reports 88.31% development validation accuracy, but its webcam accuracy hasn't been independently established and it uses a different preprocessing contract, so it isn't integrated. Other future work is fingerspelling for B, M, S, I and T and continuous sentence recognition. All of it depends on Luzain and on licensing clearance; today's demo uses the frozen baseline."

## If HELLO shows "Unsure" or "Rejected"

- "Unsure - please sign again": the top probability was below 0.60. Say "the model wasn't confident enough, so it doesn't guess", then sign once more: slower, the whole sign inside the 3 seconds, hands clearly in frame. After two "Unsure" results, move on. Do not lower the threshold during the demo.
- "Rejected: hands seen in only ...": MediaPipe saw the hands in fewer than a third of the frames. Check lighting and distance and try again.

## Fallback if Chrome or the camera fails

- **Camera busy or denied:** close other apps using it (Teams, Zoom, Camera app), reload the recorder tab and allow the camera. Check `chrome://settings/content/camera`.
- **"Model not loaded - see console" or `[TEST - no model]` captions:** `chrome://extensions` -> Reload SignSync, reload both tabs. If it persists, explain the pipeline with the test captions and show the results in docs/TEST_RESULTS.md.
- **Chrome unusable:** run `bash tools/run_part_b.sh` in a terminal (replays recorded takes through the same preprocessing, model and caption logic, and prints captions and timings), then show the threshold sweep and fixture parity tables in docs/TEST_RESULTS.md.
- Do not run new code or change settings during the demo.

## What not to claim

- Not sentence translation, not continuous signing, not fingerspelling, not a general ASL recogniser.
- Do not present the 47% figure as ours: it is Luzain's held-out result, not measured in this project.
- Webcam results are from one signer and 41 takes. On Luzain's 8 private webcam fixtures, the predicted word matched the intended label in 0/8 cases (those intended labels were not independently verified).
- The model's licence for redistribution is not cleared yet; that is why the weights are not in the submission.
- Do not call 0.60 calibrated or validated: it is an experimental demo threshold, not calibrated or validated (the model owner's wording), chosen from 41 takes from one signer.
- Do not present the model owner's own webcam test or the 88.31% figure as our results.
- Do not run the live recognition part without written confirmation that a local demo with the weights is allowed.
- A mirrored preview in the model owner's earlier webcam trials is a possible, unverified cause of the FAMILY/GOOD/BAD failures; do not state it as the cause.
