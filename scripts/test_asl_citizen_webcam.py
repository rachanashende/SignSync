"""EXPERIMENTAL frozen 40-word webcam harness. R record, S predict, C clear, Q quit; L toggles skeleton.

No video/images/landmarks/personal predictions are saved. Versioned reports store
timing/coverage only. --smoke-test uses TRAIN data, never a camera or TEST data.
--camera-smoke-test previews for at most --smoke-seconds, without recording signs.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from uuid import uuid4

try:
    import cv2
    import mediapipe as mp
    import numpy as np
    import tensorflow as tf
    import export_integration_samples as integration
    import shoulder_xy_features as shoulder
    from asl_skeleton_overlay import draw_skeleton
    from asl_recording_safety import readiness, validate_frames
    from extract_landmarks_batch import pack_result
    from test_asl_webcam import TimestampClock, LandmarkBuffer, open_camera
    from train_asl_citizen_40 import validate_probabilities
    import train_asl_citizen_shoulder_xy as preservation
except ImportError as error:
    module = (getattr(error,"name","") or str(error)).split(".")[0]
    package = {"cv2":"opencv-python","tensorflow":"tensorflow","mediapipe":"mediapipe","numpy":"numpy","pandas":"pandas"}.get(module,module)
    raise SystemExit(f"Missing dependency: {package} (module {module}). Use the existing project environment; nothing was installed. {error}")

ROOT = Path(__file__).resolve().parents[1]
READY = ROOT/"dataset/model_ready/ASL_CITIZEN_40_SHOULDER_XY_v1/run_20261115T154728Z_0d38e660"
REFERENCE = ROOT/"results/evaluation/asl_citizen_shoulder_xy/run_20261115T154728Z_0d38e660"
MODEL = ROOT/"models/asl_citizen_shoulder_xy/run_20261115T154728Z_0d38e660/best_model.keras"
EXPECTED_SHA256 = "ea53c031581b54d71ed8e2cc17e6f122ba62d3b8e905c9fbf3d11a6472bb9efd"
WINDOW = "EXPERIMENTAL frozen ASL Citizen - isolated words"


class Timing:
    def __init__(self):
        self.count = 0;self.total = 0.;self.minimum = None;self.maximum = None

    def add(self, milliseconds):
        if not math.isfinite(milliseconds) or milliseconds < 0:raise ValueError("Invalid measured latency.")
        self.count += 1;self.total += milliseconds
        self.minimum = milliseconds if self.minimum is None else min(self.minimum,milliseconds)
        self.maximum = milliseconds if self.maximum is None else max(self.maximum,milliseconds)

    def summary(self):
        return dict(count=self.count,mean_ms=self.total/self.count if self.count else None,min_ms=self.minimum,max_ms=self.maximum)


def convert_recording(buffer):
    """Accept RAW landmark buffers only; never re-normalize prepared model arrays."""
    if not isinstance(buffer,LandmarkBuffer):raise TypeError("Expected raw LandmarkBuffer, not packed/normalized arrays.")
    if buffer.truncated:raise ValueError("Incomplete recording: buffer limit exceeded.")
    validate_frames(buffer)
    identity,slots = buffer.to_sequence()  # Trusted packing, nearest timestamps, right-padding.
    features,stats = shoulder.transform_sequence(identity)  # Exactly one transform; input is a fresh identity copy.
    return np.ascontiguousarray(features[None],dtype=np.float32),slots,stats


def quality(buffer,batch):
    frames = list(buffer.frames)
    n = len(frames)
    if not n:raise ValueError("Empty recording.")
    flags = np.array([[ok and f["left_hand_present"],ok and f["right_hand_present"],ok and f["pose_present"]] for _,f,ok in frames],dtype=bool)
    real = batch[0,:,148] == 1
    return dict(captured_frames=n,recording_seconds=buffer.duration,
        measured_capture_fps=(n-1)/buffer.duration if n>1 and buffer.duration>0 else None,
        left_hand_coverage=float(flags[:,0].mean()),right_hand_coverage=float(flags[:,1].mean()),
        either_hand_coverage=float((flags[:,0]|flags[:,1]).mean()),pose_coverage=float(flags[:,2].mean()),
        successful_frames_without_hands=sum(ok and not(f["left_hand_present"] or f["right_hand_present"]) for _,f,ok in frames),
        inference_error_frames=sum(not ok for _,_,ok in frames),padding_frames=int((~real).sum()),
        selected_either_hand_coverage=float(np.mean((batch[0,real,144] == 1)|(batch[0,real,145] == 1))))


class Recording:
    def __init__(self,max_frames=300,max_seconds=15.):
        self.buffer = LandmarkBuffer(max_frames,max_seconds)
        self.active = False;self.result = None
        self.message = "Press R, perform ONE complete word, then S. Boundaries are user-selected."
        self.extraction = Timing();self.processing = Timing()

    def start(self):
        self.buffer.clear();self.active = True;self.result = None
        self.extraction = Timing();self.processing = Timing()
        self.message = "RECORDING ONE SIGN. Press S when finished."

    def clear(self):
        self.buffer.clear();self.active = False;self.result = None
        self.message = "Cleared. R starts a fresh sign."

    def add(self,timestamp,packed,ok,extraction_ms):
        if not self.active:return False
        self.buffer.append(timestamp,packed,ok)
        if self.buffer.truncated:
            self.clear();self.message = "Recording limit reached: incomplete buffer discarded. Press R again."
            return False
        self.extraction.add(extraction_ms)
        return True

    def stop(self,model,names):
        if not self.active:
            self.message = "No active recording. Press R first.";return None
        self.active = False
        if not self.buffer.frames:
            self.message = "Empty recording; no prediction made.";return None
        self.result = None
        reason = readiness(self.buffer)
        if reason:
            self.message = reason;return None
        started = time.perf_counter()
        batch,_,stats = convert_recording(self.buffer)
        converted = time.perf_counter()
        p = model(batch,training=False).numpy()
        finished = time.perf_counter()
        validate_probabilities(p,1)
        order = np.argsort(-p[0],kind="stable")[:3]
        self.result = dict(top3=[(names[int(i)],float(p[0,i])) for i in order])
        measured = dict(**quality(self.buffer,batch),sequence_conversion_ms=(converted-started)*1000,
            model_inference_ms=(finished-converted)*1000,stop_to_preview_ms=None,
            shoulder_fallback_frames=stats["fallback_frames"],
            mean_landmark_extraction_ms=self.extraction.summary()["mean_ms"],
            mean_frame_processing_ms=self.processing.summary()["mean_ms"])
        self.result["metrics"] = measured
        self.message = "Unverified candidates; NOT a caption or confirmation of a valid sign."
        if measured["either_hand_coverage"] == 0:self.message = "WARNING: no hands detected. Scores do not establish a sign."
        return measured


def validate_contract(model,labels,config,training):
    names = labels.get("index_to_class",[])
    if model.input_shape != (None,60,149) or model.output_shape != (None,40):raise ValueError("Frozen model must be (None,60,149) -> (None,40).")
    if (len(names) != 40 or len(set(names)) != 40 or labels.get("class_to_index") != {name:i for i,name in enumerate(names)} or
            training["unchanged_training_policy"]["class_to_index"] != labels["class_to_index"] or labels.get("contract_version") != shoulder.VERSION):
        raise ValueError("Frozen 40-class order or representation mismatch.")
    for key,value in shoulder.configuration().items():
        if config.get(key) != value:raise ValueError("Frozen transform mismatch: "+key)


def load_assets():
    task = ROOT/"models/holistic_landmarker.task"
    for path in (MODEL,task,READY/"labels.json",READY/"transform_config.json"):
        if not path.is_file():raise FileNotFoundError("Required existing file missing: "+str(path))
    actual = integration.sha256(MODEL)
    if actual != EXPECTED_SHA256:raise ValueError(f"Frozen model SHA-256 mismatch: {actual}; no inference allowed.")
    config = json.loads((READY/"transform_config.json").read_text())
    labels = json.loads((READY/"labels.json").read_text())
    if labels != json.loads((MODEL.parent/"labels.json").read_text()):raise ValueError("Model and dataset label documents differ.")
    preprocessing = json.loads((Path(config["source_dataset"])/"preprocessing_config.json").read_text())
    for path,digest in ((Path(shoulder.__file__),config["transform_source_sha256"]),
                        (Path(integration.__file__),preprocessing["converter_sha256"]),
                        (ROOT/"scripts/extract_landmarks_batch.py",preprocessing["extractor_sha256"]),
                        (ROOT/"scripts/prepare_gru_dataset.py",preprocessing["feature_validator_sha256"]),
                        (task,preprocessing["model_sha256"])):
        if integration.sha256(path) != digest:raise ValueError("Frozen pipeline/asset changed: "+str(path))
    vision = getattr(getattr(mp,"tasks",None),"vision",None)
    if mp.__version__ != preprocessing["mediapipe_version"] or not all(hasattr(vision,key) for key in ("HolisticLandmarker","HolisticLandmarkerOptions","RunningMode")):
        raise ValueError(f"Requires original MediaPipe {preprocessing['mediapipe_version']} Tasks Holistic VIDEO API; installed {mp.__version__}. No API/schema fallback.")
    training = json.loads((REFERENCE/"experiment_config.json").read_text())
    started = time.perf_counter();model = tf.keras.models.load_model(MODEL,compile=False)
    loaded = time.perf_counter()
    validate_contract(model,labels,config,training)
    expected = json.loads((REFERENCE/"test_results.json").read_text())["transformed_data_hashes"]["X_train.npy"]
    if integration.sha256(READY/"X_train.npy") != expected:raise ValueError("TRAIN smoke fixture changed.")
    sample = np.load(READY/"X_train.npy",allow_pickle=False,mmap_mode="r")[:1].copy()
    warmup_start = time.perf_counter();model(sample,training=False).numpy()
    warmup_end = time.perf_counter()
    p = model(sample,training=False).numpy();finished = time.perf_counter()
    validate_probabilities(p,1)
    smoke = dict(scope="Prepared TRAIN fixture only; NOT webcam accuracy or latency",output_shape=list(p.shape),
        predicted_class=labels["index_to_class"][int(p[0].argmax())],raw_score=float(p.max()),
        model_load_ms=(loaded-started)*1000,model_warmup_ms=(warmup_end-warmup_start)*1000,
        post_warmup_fixture_inference_ms=(finished-warmup_end)*1000)
    return model,labels["index_to_class"],task,smoke


def create_detector(task):
    options = mp.tasks.vision.HolisticLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(task)),running_mode=mp.tasks.vision.RunningMode.VIDEO)
    return mp.tasks.vision.HolisticLandmarker.create_from_options(options)


def extract_frame(detector,frame,timestamp,display_result=None):
    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)  # Source orientation always; display mirroring is later.
    result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),timestamp)
    if display_result is not None:display_result.append(result)  # Display-only reference; not part of packed/model data.
    return pack_result(result)


def render(frame,packed,recording,mp_status,mirror,metrics,show_skeleton=True,pose_landmarks=None,overlay_timing=None):
    image = frame.copy()
    if show_skeleton:
        draw_started = time.perf_counter()
        draw_skeleton(image,packed,pose_landmarks)
        if overlay_timing is not None:overlay_timing.add((time.perf_counter()-draw_started)*1000)
    if mirror:image = cv2.flip(image,1)
    image = cv2.resize(image,(960,round(image.shape[0]*960/image.shape[1])))
    image = cv2.copyMakeBorder(image,245,0,0,0,cv2.BORDER_CONSTANT,value=(22,22,22))
    lines = ["EXPERIMENTAL 40-word ASL test: predictions may be incorrect. No automatic captions.",
        f"R record | S stop + predict | C clear | Q quit | L skeleton {'ON' if show_skeleton else 'OFF'} | No video saved",
        f"Camera ACTIVE | Holistic Tasks {mp.__version__} | {'RECORDING' if recording.active else 'IDLE / stopped'} | captured {len(recording.buffer.frames)} frames / {recording.buffer.duration:.2f}s",
        f"Input RGB UNFLIPPED | {'MIRRORED DISPLAY ONLY' if mirror else 'Source display'} | anatomical L=green R=orange | {mp_status}",
        recording.message,"Raw softmax scores are uncalibrated; no trained idle/no-sign class."]
    if recording.result:
        lines += ["Top 3 (unverified): "+" | ".join(f"{name}: {score:.4f}" for name,score in recording.result["top3"])]
        m = recording.result["metrics"]
        end = f"{m['stop_to_preview_ms']:.1f}" if m["stop_to_preview_ms"] is not None else "pending"
        lines += [f"Captured hand coverage L {m['left_hand_coverage']:.1%} / R {m['right_hand_coverage']:.1%} / either {m['either_hand_coverage']:.1%}; pose {m['pose_coverage']:.1%}; errors {m['inference_error_frames']}",
                  f"Convert {m['sequence_conversion_ms']:.1f} ms | model {m['model_inference_ms']:.1f} ms | S-event -> preview {end} ms | pads {m['padding_frames']}"]
    else:
        lines += ["No prediction. Short recordings are right-padded; boundaries are not automatically verified."]
    for i,text in enumerate(lines):cv2.putText(image,text[:145],(10,23+i*25),cv2.FONT_HERSHEY_SIMPLEX,.47,(80,210,255) if i==0 else (245,245,245),1,cv2.LINE_AA)
    return image


def run_camera(args,model,names,task,session):
    recording = Recording(args.max_frames,args.max_seconds)
    capture = None;detector = None
    clock = TimestampClock();origin = None
    frames = 0;first_arrival = last_arrival = None;pending_key = None;first_for_detector = True
    camera_read = Timing();mp_steady = Timing();mp_first = Timing();processing = Timing();setup = Timing()
    overlay_timing = Timing();show_skeleton = True;overlay_toggles = 0
    session.update(camera_opened=False,preview_submissions=0,recordings=[],camera_smoke=args.camera_smoke_test)
    try:
        t = time.perf_counter();detector = create_detector(task);setup.add((time.perf_counter()-t)*1000)
        session["mediapipe_initialized"] = True
        capture = open_camera(args.camera);session["camera_opened"] = True
        cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL)
        started = time.perf_counter()
        while True:
            if args.camera_smoke_test and time.perf_counter()-started >= args.smoke_seconds:break
            read_start = time.perf_counter();ok,frame = capture.read();arrival = time.perf_counter()
            camera_read.add((arrival-read_start)*1000)
            if not ok or frame is None or frame.size == 0:raise RuntimeError("Camera read failed/disconnected. Partial recording was not predicted.")
            frames += 1
            if first_arrival is None:first_arrival = arrival
            last_arrival = arrival
            if origin is None:origin = arrival
            timestamp = clock.next((arrival-origin)*1000)
            work = time.perf_counter();mp_status = "OK"
            display_result = []
            try:
                packed = extract_frame(detector,frame,timestamp,display_result=display_result);inference_ok = True
            except (ValueError,RuntimeError,AttributeError,cv2.error) as error:
                packed = pack_result(None);inference_ok = False
                session["inference_errors"] = session.get("inference_errors",0)+1
                mp_status = "ERROR: "+str(error)
            extraction_ms = (time.perf_counter()-work)*1000
            pose_landmarks = getattr(display_result[0],'pose_landmarks',None) if display_result else None
            (mp_first if first_for_detector else mp_steady).add(extraction_ms);first_for_detector = False
            added = recording.add(timestamp,packed,inference_ok,extraction_ms)
            mp_status += f" L={int(packed['left_hand_present'])} R={int(packed['right_hand_present'])} pose={int(packed['pose_present'])}"
            cv2.imshow(WINDOW,render(frame,packed,recording,mp_status,args.mirror_preview,session,show_skeleton,pose_landmarks,overlay_timing))
            session["preview_submissions"] += 1
            polled = cv2.waitKey(1)&0xFF
            key = pending_key if pending_key is not None else polled
            pending_key = polled if pending_key is not None and polled != 255 else None
            elapsed = (time.perf_counter()-work)*1000
            processing.add(elapsed)
            if added:recording.processing.add(elapsed)
            if key in (ord('q'),ord('Q')) or cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE) < 1:break
            if key in (ord('l'),ord('L')):
                show_skeleton = not show_skeleton;overlay_toggles += 1
            if args.camera_smoke_test:continue  # No sign predictions or recording in bounded camera smoke.
            if key in (ord('r'),ord('R')):
                detector.close();detector = None
                t = time.perf_counter();detector = create_detector(task);setup.add((time.perf_counter()-t)*1000)
                clock = TimestampClock();origin = None;first_for_detector = True
                recording.start()
            elif key in (ord('c'),ord('C')):recording.clear()
            elif key in (ord('s'),ord('S')):
                stop_time = time.perf_counter()
                try:
                    result = recording.stop(model,names)
                    if result is not None:
                        cv2.imshow(WINDOW,render(frame,packed,recording,mp_status,args.mirror_preview,session,show_skeleton,pose_landmarks,overlay_timing))
                        session["preview_submissions"] += 1
                        next_key = cv2.waitKey(1)&0xFF
                        pending_key = next_key if next_key != 255 else None
                        result["stop_to_preview_ms"] = (time.perf_counter()-stop_time)*1000
                        session["recordings"].append(dict(result))  # Timings/coverage only, no predicted words.
                        print(json.dumps(dict(top3=recording.result["top3"],metrics=result),indent=2))
                except (ValueError,RuntimeError,tf.errors.OpError) as error:
                    recording.result = None;recording.message = "Prediction failed: "+str(error)
                    session["prediction_errors"] = session.get("prediction_errors",0)+1
        session["camera_status"] = "Camera stream opened, frames decoded and preview submitted; no human sign accuracy verified."
    finally:
        if capture is not None:capture.release()
        if detector is not None:detector.close()
        try:cv2.destroyAllWindows()
        except cv2.error:pass
        session.update(frames_decoded=frames,measured_capture_fps=(frames-1)/(last_arrival-first_arrival) if frames>1 and last_arrival>first_arrival else None,
            camera_read_latency=camera_read.summary(),frame_processing_latency=processing.summary(),
            mediapipe_first_frame_latency=mp_first.summary(),mediapipe_steady_latency=mp_steady.summary(),mediapipe_creation_latency=setup.summary(),
            timestamp_repairs_last_detector=clock.repairs,resources_released=True)
        session.update(skeleton_overlay_latency=overlay_timing.summary(),skeleton_visible_at_exit=show_skeleton,skeleton_toggles=overlay_toggles)


def save_report(folder,session):
    (folder/"session_summary.json").write_text(json.dumps(session,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    if session.get("recordings"):
        with (folder/"recording_metrics.csv").open("x",newline="",encoding="utf-8") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(session["recordings"][0]));writer.writeheader();writer.writerows(session["recordings"])
    lines = ["# EXPERIMENTAL frozen ASL Citizen webcam harness","",
        f"Mode: {session['mode']}; status: {session['status']}. Error: {session.get('error','none')}.",
        f"Frozen model: `{MODEL}`; expected/verified SHA-256 `{EXPECTED_SHA256}` (verified only if assets_loaded=true in session_summary.json). Uses exact40-label shoulder XY version `{shoulder.VERSION}`. No TEST arrays, labels, predictions or per-clip metadata are read. Known aggregate held-out result47.17%/.45954 is context supplied by the user, never a tuning target.","",
        "```powershell", "Set-Location -LiteralPath 'C:\\Users\\Luzain Sara\\ASL_Recognition_Project'",
        ".\\.venv\\Scripts\\python.exe -B scripts/test_asl_citizen_webcam.py", "```","",
        "Automated non-camera checks: `.\\.venv\\Scripts\\python.exe -B scripts/test_asl_citizen_webcam_unit.py`. They are not automatically rerun on every webcam launch; see the versioned validation results for the tested code. Saved-model-only smoke: add `--smoke-test`. Bounded preview smoke: add `--camera-smoke-test --smoke-seconds 3`.","",
        "R starts/restarts one isolated sign and resets Holistic VIDEO tracking as in a new training video; S stops and displays raw top3; C clears; Q quits. L shows/hides skeleton lines and points, enabled by default. Optional --mirror-preview flips the already-drawn preview only; anatomical hand/arm mapping never swaps. No rolling predictions, captions, confidence threshold, retraining or exports. No video/images/landmark coordinates or personal prediction labels are saved. Console/UI show predictions; reports save timing/coverage only.","",
        "## Exact conversion and parity scope","",
        "Raw Tasks result -> extract_landmarks_batch.pack_result -> existing LandmarkBuffer.to_sequence/export_integration_samples.convert_sequence (timestamp-nearest60, earlier ties; short right-padding) -> shoulder_xy_features.transform_sequence ONCE -> (1,60,149) float32. Raw buffers are not modified; already-transformed prepared data bypasses the transform for model warm-up. Missingness is from flags, never zero XYZ. Failed inference stays real/unknown; absent groups and pads stay zero. Z and flags stay unchanged. No legacy API or feature substitution.",
        "Live timestamps use monotonic frame-arrival time after capture.read, repaired strictly increasing, whereas saved video uses frame-index/reported-FPS estimates. Conditional landmark+timestamp parity can be exact; sensor cadence, dropped/queued camera frames, exposure, MediaPipe output reproducibility and manually chosen sign boundaries cannot be claimed identical to offline videos. Numeric timestamps are not extra model features. There is no trained idle/no-sign class; scores from hand-absent recordings do not establish a valid sign.","",
        "## Actual measurements","",f"Read-only TRAIN fixture model smoke (NOT webcam results): {session.get('model_smoke')}.",
        f"Camera opened: {session.get('camera_opened',False)}; decoded frames: {session.get('frames_decoded',0)}; preview submissions: {session.get('preview_submissions',0)}; measured read throughput FPS: {session.get('measured_capture_fps')}.",
        f"Camera read latency: {session.get('camera_read_latency')}; frame processing: {session.get('frame_processing_latency')}; MP first-frame: {session.get('mediapipe_first_frame_latency')}; MP steady (after first frame of each detector): {session.get('mediapipe_steady_latency')}.",
        f"Skeleton draw-only timing: {session.get('skeleton_overlay_latency')}. Pose visibility/presence scores, when available, use a display-only .5 gate. Missing scores remain unknown; finite in-frame coordinates and group masks still apply. Same-side pose/hand wrists connect only within .1 image diagonal. These drawing gates do not change model flags or features. Existing timing boundaries remain unchanged; added drawing work stays inside frame processing and S-to-preview timing.",
        f"Completed user recordings: {len(session.get('recordings',[]))}. See recording_metrics.csv if present. No live conversion/inference/stop latency is claimed if no recording was predicted. Model startup warm-up is excluded from subsequent timing. Frame-processing time covers RGB/Tasks/packing/annotation/preview/poll; prediction and detector-reset pauses are separate. FPS is actual capture-read throughput including processing/pauses, not sensor exposure FPS. Coverage is per captured frame, with failures separate; selected-frame coverage/padding are separate fields.",
        "S end-to-end timing starts when waitKey reports S and ends after the prediction preview is submitted with imshow plus event pumping. Physical key-down and photon/display latency are not measurable here. All recorded times use perf_counter; Python measurements do not establish Chrome/Google Meet latency.","",
        f"Preservation: {session.get('preservation')}. No existing data/models/reports/source videos/environment files are modified. See session_summary.json for actual runtime versions and outcomes.","",
        "## One next action","",
        "Run the harness locally and manually test the frozen vocabulary with R/S, checking predictions and timing/coverage reports before JavaScript integration; do not tune against TEST."]
    (folder/"run_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke-test",action="store_true")
    modes.add_argument("--camera-smoke-test",action="store_true")
    parser.add_argument("--camera",type=int,default=0)
    parser.add_argument("--smoke-seconds",type=float,default=3.)
    parser.add_argument("--mirror-preview",action="store_true")
    parser.add_argument("--max-frames",type=int,default=300)
    parser.add_argument("--max-seconds",type=float,default=15.)
    args = parser.parse_args(argv)
    if args.camera < 0 or args.max_frames < 2 or not math.isfinite(args.max_seconds) or args.max_seconds <= 0 or not math.isfinite(args.smoke_seconds) or not 1 <= args.smoke_seconds <= 10:
        parser.error("Camera must be >=0, max-frames>=2, max-seconds positive, smoke-seconds in1..10.")
    return args


def main(argv=None):
    args = parse_args(argv)
    folder = ROOT/"results/evaluation/asl_citizen_webcam"/(datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_")+uuid4().hex[:8])
    folder.mkdir(parents=True,exist_ok=False)
    before = preservation.preservation_snapshot()
    for name in ("labels.json","sample_manifest.csv","transform_config.json","X_train.npy","y_train.npy","X_val.npy","y_val.npy"):
        path = READY/name
        if path.is_file():before[path.relative_to(ROOT).as_posix()]["sha256"] = integration.sha256(path)
    session = dict(mode="saved_train_smoke" if args.smoke_test else "bounded_camera_smoke" if args.camera_smoke_test else "manual_isolated_webcam",
        status="starting",camera_opened=False,recordings=[],versions=dict(python=sys.version,numpy=np.__version__,opencv=cv2.__version__,mediapipe=mp.__version__,tensorflow=tf.__version__))
    print("REPORT_DIR="+str(folder),flush=True)
    code = 0
    try:
        model,names,task,smoke = load_assets()
        session.update(assets_loaded=True,model_sha256=integration.sha256(MODEL),label_order=names,model_smoke=smoke)
        print(json.dumps(smoke,indent=2),flush=True)
        print("EXPERIMENTAL; raw scores only; no idle class or automatic captions. R / S / C / Q; L skeleton toggle.",flush=True)
        if not args.smoke_test:run_camera(args,model,names,task,session)
        session["status"] = "completed"
    except KeyboardInterrupt:
        session.update(status="interrupted",error="User interruption; partial recording not predicted.");code = 130
    except (OSError,ValueError,RuntimeError,KeyError,cv2.error,tf.errors.OpError) as error:
        session.update(status="failed",error=str(error));print("ERROR: "+str(error),file=sys.stderr,flush=True);code = 1
    finally:
        session["preservation"] = preservation.d.check_preservation(before)
        save_report(folder,session)
        print(json.dumps(session,indent=2,allow_nan=False),flush=True)
    return code


if __name__ == "__main__":sys.exit(main())
