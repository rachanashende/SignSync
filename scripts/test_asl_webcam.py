r"""EXPERIMENTAL local webcam tester: exploratory test accuracy was only 1/6.

PowerShell from the project root:
    .\.venv\Scripts\python.exe -B scripts/test_asl_webcam.py --smoke-test
    .\.venv\Scripts\python.exe -B scripts/test_asl_webcam.py

Manual isolated recording: R start/restart, S stop + predict, C clear, Q quit.
Optional --rolling uses an unsegmented window; R/S are disabled in that mode.
--mirror-preview flips DISPLAY ONLY, after inference and landmark drawing.
No video, landmarks, or predictions are saved by this app. No training/downloads.

Preprocessing reuses extract_landmarks_batch.pack_result and the integration
exporter's convert_sequence verbatim. Input RGB is never flipped. Capture times
use monotonic elapsed milliseconds, repaired with max(previous+1, round(ms)) as
in existing VIDEO code. Live cadence can differ from the training clips.
Short recordings right-pad zeros; long recordings use timestamp-nearest sampling.
The readiness thresholds are engineering safeguards, not verified sign boundaries.
Softmax confidence is uncalibrated; there is no trained idle/no-sign class.
"""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys
import time

try:
    import cv2
    import mediapipe as mp
    import numpy as np
    import tensorflow as tf
    import export_integration_samples as integration
    from extract_landmarks_batch import pack_result
    from test_landmark_extraction import annotate
    from train_gru_baseline import load_inputs, output_paths, validate_probabilities
except ImportError as error:
    module = (getattr(error, "name", "") or str(error)).split(".")[0]
    package = {"cv2": "opencv-python", "tensorflow": "tensorflow", "mediapipe": "mediapipe",
               "numpy": "numpy", "pandas": "pandas", "matplotlib": "matplotlib"}.get(module, module)
    raise SystemExit(f"Missing dependency: {package} (module {module}). Use the working project environment. Nothing installed. {error}")


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WINDOW = "EXPERIMENTAL ASL - local isolated-sign tester"


class TimestampClock:
    def __init__(self):
        self.last = -1
        self.repairs = 0

    def next(self, elapsed_ms):
        if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
            raise ValueError("Capture time must be finite and nonnegative.")
        rounded = round(elapsed_ms)
        timestamp = max(self.last + 1, rounded)
        self.repairs += timestamp != rounded
        self.last = timestamp
        return timestamp


class LandmarkBuffer:
    """Bound raw landmark frames by both count and duration, keeping masks intact."""
    def __init__(self, max_frames=300, max_seconds=15):
        if max_frames < 2 or not math.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("Buffer needs >=2 frames and a positive finite duration.")
        self.max_frames = max_frames
        self.max_ms = max_seconds * 1000
        self.frames = deque()
        self.truncated = False

    def clear(self):
        self.frames.clear()
        self.truncated = False

    def append(self, timestamp, packed, inference_ok):
        if not isinstance(timestamp, (int, np.integer)) or timestamp < 0:
            raise ValueError("Buffer timestamps must be nonnegative integer milliseconds.")
        if self.frames and timestamp <= self.frames[-1][0]:
            raise ValueError("Buffer timestamps must strictly increase; repair capture time before inference.")
        self.frames.append((int(timestamp), packed, bool(inference_ok)))
        while len(self.frames) > self.max_frames or self.frames[-1][0] - self.frames[0][0] > self.max_ms:
            self.frames.popleft()
            self.truncated = True

    @property
    def duration(self):
        return (self.frames[-1][0] - self.frames[0][0]) / 1000 if len(self.frames) > 1 else 0.0

    def readiness(self, min_frames, min_duration, isolated=True):
        if not self.frames:
            return "No recording/window frames."
        if isolated and self.truncated:
            return "Recording exceeded its limit; earlier frames were lost. Press R and record again."
        if len(self.frames) < min_frames or self.duration < min_duration:
            return f"Not ready: need >= {min_frames} frames and {min_duration:.2f}s; complete sign is not established."
        if not any(ok and (frame["left_hand_present"] or frame["right_hand_present"])
                   for _, frame, ok in self.frames):
            return "Not ready: no successful hand detections; absent and failed inference are not signs."
        return ""

    def to_sequence(self):
        if not self.frames:
            raise ValueError("Cannot convert an empty recording.")
        keys = self.frames[0][1].keys()
        arrays = {key: np.asarray([frame[key] for _, frame, _ in self.frames]) for key in keys}
        arrays.update(frame_indices=np.arange(len(self.frames), dtype=np.int64),
                      timestamps_ms=np.asarray([timestamp for timestamp, _, _ in self.frames], dtype=np.int64),
                      inference_ok=np.asarray([ok for _, _, ok in self.frames], dtype=np.bool_))
        return integration.convert_sequence(arrays)


def validate_model_contract(model, labels, config):
    if model.input_shape != (None, 60, 149) or model.output_shape != (None, 10):
        raise ValueError(f"Incompatible model shapes: {model.input_shape} -> {model.output_shape}; need (None,60,149) -> (None,10).")
    expected = {label: index for index, label in enumerate(integration.LABELS)}
    if (labels.get("class_to_index") != expected or labels.get("index_to_class") != integration.LABELS
        or labels.get("num_classes") != 10 or labels.get("contract_version") != integration.CONTRACT_VERSION
        or config.get("class_to_index") != expected or config.get("index_to_class") != integration.LABELS
        or config.get("contract_version") != integration.CONTRACT_VERSION):
        raise ValueError("labels.json, trained model configuration and provisional feature/label order disagree.")


def load_assets(root):
    model_path, results = output_paths(root)
    task_path = root / "models/holistic_landmarker.task"
    for path in (model_path, task_path, root / "dataset/model_ready/PROVISIONAL_v1/labels.json", results / "training_config.json"):
        if not path.is_file():
            raise FileNotFoundError(f"Required existing asset missing: {path}. No downloads attempted.")
    vision = getattr(getattr(mp, "tasks", None), "vision", None)
    if not all(hasattr(vision, name) for name in ("HolisticLandmarker", "HolisticLandmarkerOptions", "RunningMode")):
        raise ValueError("Installed MediaPipe lacks Tasks Holistic VIDEO support. No legacy/schema fallback is allowed.")
    arrays, labels, _ = load_inputs(root)
    config = json.loads((results / "training_config.json").read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(model_path, compile=False)
    validate_model_contract(model, labels, config)
    probabilities = model(arrays["X_train"][:1], training=False).numpy()
    validate_probabilities(probabilities, 1)
    index = int(probabilities[0].argmax())
    smoke = dict(status="READ-ONLY SMOKE; NOT WEBCAM VALIDATION", output_shape=list(probabilities.shape),
                 predicted_class=labels["index_to_class"][index], confidence=float(probabilities[0, index]))
    return model, labels["index_to_class"], task_path, smoke


def predict_buffer(buffer, model, labels, threshold=0.60, min_frames=8, min_duration=0.5, isolated=True):
    reason = buffer.readiness(min_frames, min_duration, isolated)
    if reason:
        raise ValueError(reason)
    sequence, slots = buffer.to_sequence()
    probabilities = model(sequence[np.newaxis], training=False).numpy()
    validate_probabilities(probabilities, 1)
    order = np.argsort(-probabilities[0], kind="stable")[:3]
    confidence = float(probabilities[0, order[0]])
    return dict(status="LOW CONFIDENCE" if confidence < threshold else "CANDIDATE (unverified)",
                word=labels[int(order[0])], confidence=confidence,
                top3=[(labels[int(index)], float(probabilities[0, index])) for index in order],
                mode="ISOLATED user-stopped; boundaries unverified" if isolated else "ROLLING window; NOT a segmented sign",
                frames=len(buffer.frames), seconds=buffer.duration, padding_frames=int((slots < 0).sum()),
                inference_error_frames=sum(not ok for _, _, ok in buffer.frames))


class ManualRecording:
    def __init__(self, buffer):
        self.buffer = buffer
        self.recording = False
        self.message = "Press R, perform ONE word, then S. Boundaries remain user-selected."
        self.result = None

    def start(self):
        self.buffer.clear()
        self.recording = True
        self.result = None
        self.message = "RECORDING one isolated sign; press S when finished."

    def clear(self):
        self.buffer.clear()
        self.recording = False
        self.result = None
        self.message = "Cleared. Press R to start a fresh recording."

    def add(self, timestamp, packed, inference_ok):
        if self.recording:
            self.buffer.append(timestamp, packed, inference_ok)
            if self.buffer.truncated:
                self.clear()
                self.message = "LIMIT REACHED: incomplete recording discarded. Press R and record a shorter sign."

    def stop(self, model, labels, args):
        if not self.recording:
            self.message = "No active recording. Press R before S."
            return
        self.recording = False
        try:
            self.result = predict_buffer(self.buffer, model, labels, args.confidence_threshold,
                                         args.min_frames, args.min_duration, isolated=True)
            self.message = "User-stopped recording tested; prediction does not verify a complete/correct sign."
            print(json.dumps(self.result, indent=2))
        except (ValueError, RuntimeError, tf.errors.OpError) as error:
            self.result = None
            self.message = str(error)
            print(f"Prediction blocked/failed: {error}", file=sys.stderr)


def open_camera(index):
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open camera {index}. Check Windows camera privacy/desktop-app permission, close other camera apps, or try --camera 1.")
    return capture


def render_preview(frame, result, mirror, mode, buffer, mp_status, message, prediction, threshold):
    # All drawing/mirroring happens AFTER inference, on a copy.
    image = annotate(frame, result) if result is not None else frame.copy()
    if mirror:
        image = cv2.flip(image, 1)
    width = 1000
    image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])))
    preview = cv2.copyMakeBorder(image, 225, 0, 0, 0, cv2.BORDER_CONSTANT, value=(22, 22, 22))
    lines = ["EXPERIMENTAL ASL: only 1/6 exploratory test accuracy (16.7%). Not reliable recognition.",
             f"Mode: {mode} | {'Mirrored display ONLY' if mirror else 'Source orientation, no flip'} | No video saved",
             "R: record / S: stop + predict / C: clear / Q: quit (R/S only in manual mode)",
             f"Camera ACTIVE | MediaPipe: {mp_status} | captured: {len(buffer.frames)} frames / {buffer.duration:.2f}s",
             message, f"Confidence threshold: {threshold:.2f}; no trained idle/no-sign class; confidence is NOT proof of a sign."]
    if prediction:
        lines += [f"{prediction['status']} | top candidate: {prediction['word']} ({prediction['confidence']:.1%})",
                  "Top 3: " + " | ".join(f"{label} {score:.1%}" for label, score in prediction["top3"]),
                  prediction["mode"] + f" | padding={prediction['padding_frames']} | inference errors={prediction['inference_error_frames']}"]
    else:
        lines.append("No current prediction. A partial/empty buffer is not a complete sign.")
    for index, text in enumerate(lines):
        cv2.putText(preview, text[:135], (12, 23 + index * 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.51, (80, 210, 255) if index == 0 else (245, 245, 245), 1, cv2.LINE_AA)
    return preview


def run_camera(args, model, labels, task_path):
    manual = ManualRecording(LandmarkBuffer(args.max_frames, args.max_recording_seconds))
    rolling = LandmarkBuffer(args.max_frames, args.window_seconds)
    clock = TimestampClock()
    capture = None
    prediction = None
    message = "Warming rolling window; no sign segmentation." if args.rolling else manual.message
    consecutive_errors = 0
    started = time.monotonic()
    last_prediction = started
    options = mp.tasks.vision.HolisticLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(task_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )
    try:
        with mp.tasks.vision.HolisticLandmarker.create_from_options(options) as detector:
            capture = open_camera(args.camera)
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            while True:
                success, frame = capture.read()
                if not success or frame is None or frame.size == 0:
                    raise RuntimeError("Camera read failed/disconnected. No partial recording was predicted.")
                now = time.monotonic()
                timestamp = clock.next((now - started) * 1000)
                result = None
                try:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)
                    packed = pack_result(result)
                    inference_ok = True
                    consecutive_errors = 0
                    mp_status = f"OK | L={packed['left_hand_present']} R={packed['right_hand_present']} pose={packed['pose_present']}"
                except (AttributeError, ValueError, RuntimeError, cv2.error) as error:
                    result = None
                    packed = pack_result(None)
                    inference_ok = False
                    consecutive_errors += 1
                    mp_status = f"ERROR ({consecutive_errors} consecutive): {error}"
                    if consecutive_errors >= 5:
                        raise RuntimeError(f"MediaPipe repeatedly failed; stopping safely: {error}") from error
                if args.rolling:
                    rolling.append(timestamp, packed, inference_ok)
                    if now - last_prediction >= args.inference_interval:
                        last_prediction = now
                        try:
                            prediction = predict_buffer(rolling, model, labels, args.confidence_threshold,
                                                        args.min_frames, max(args.min_duration, 0.9 * args.window_seconds), isolated=False)
                            message = "Unsegmented rolling estimate; not a completed isolated sign."
                        except (ValueError, RuntimeError, tf.errors.OpError) as error:
                            prediction = None
                            message = str(error)
                    buffer = rolling
                else:
                    manual.add(timestamp, packed, inference_ok)
                    buffer = manual.buffer
                    message, prediction = manual.message, manual.result
                mode = "ROLLING (unsegmented window)" if args.rolling else f"MANUAL {'RECORDING' if manual.recording else 'IDLE / stopped'}"
                preview = render_preview(frame, result, args.mirror_preview, mode, buffer,
                                         mp_status, message, prediction, args.confidence_threshold)
                cv2.imshow(WINDOW, preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (ord("c"), ord("C")):
                    manual.clear()
                    rolling.clear()
                    prediction = None
                    message = "Cleared; warming a fresh window." if args.rolling else manual.message
                    last_prediction = now
                elif key in (ord("r"), ord("R")):
                    if args.rolling:
                        message = "R/S disabled in rolling mode; omit --rolling for isolated recording."
                    else:
                        manual.start()
                elif key in (ord("s"), ord("S")):
                    if args.rolling:
                        message = "R/S disabled in rolling mode; this window is not a segmented sign."
                    else:
                        manual.stop(model, labels, args)
        print(f"Camera session ended cleanly. Timestamp repairs: {clock.repairs}. No video saved.")
    finally:
        if capture is not None:
            capture.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Value must be positive and finite.")
    return number


def frame_count(value):
    number = int(value)
    if number < 2:
        raise argparse.ArgumentTypeError("Frame count must be at least 2.")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Read-only saved-model check, then exit WITHOUT opening a camera.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--mirror-preview", action="store_true", help="Flip preview only; inference remains unflipped RGB.")
    parser.add_argument("--confidence-threshold", type=positive_float, default=0.60)
    parser.add_argument("--min-frames", type=frame_count, default=8)
    parser.add_argument("--min-duration", type=positive_float, default=0.5)
    parser.add_argument("--max-frames", type=frame_count, default=300)
    parser.add_argument("--max-recording-seconds", type=positive_float, default=15)
    parser.add_argument("--rolling", action="store_true", help="Opt in to unsegmented rolling estimates; manual R/S disabled.")
    parser.add_argument("--window-seconds", type=positive_float, default=3)
    parser.add_argument("--inference-interval", type=positive_float, default=0.75)
    args = parser.parse_args(argv)
    if args.camera < 0 or args.confidence_threshold > 1 or args.min_frames > args.max_frames:
        parser.error("Camera index must be >=0, confidence <=1, and min-frames <= max-frames.")
    if args.min_duration > (args.window_seconds if args.rolling else args.max_recording_seconds):
        parser.error("Minimum duration cannot exceed the selected buffer's duration limit.")
    return args


def main():
    args = parse_args()
    try:
        model, labels, task_path, smoke = load_assets(PROJECT_ROOT)
        print(json.dumps(smoke, indent=2))
        print("EXPERIMENTAL: 16.7% exploratory test accuracy; softmax is uncalibrated and there is no idle class.")
        if args.smoke_test:
            return 0
        run_camera(args, model, labels, task_path)
        return 0
    except KeyboardInterrupt:
        print("Interrupted; camera/resources released. No partial recording predicted.")
        return 130
    except (OSError, ValueError, RuntimeError, KeyError, cv2.error, tf.errors.OpError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
