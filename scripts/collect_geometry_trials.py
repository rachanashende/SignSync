"""Private timed development trials; automatic capture, no R/S or saved media.

Default prints the plan. --collect requires explicit landmark-storage consent.
Self-reported prompts are NOT verified sign labels or verified boundaries.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
POSE=np.asarray([11,12,13,14,15,16,23,24],np.int64)
VERSION='ASL_WEBCAM_GEOMETRY_RAW8_v1'


def plan(scope):
    labels={'words':['you','book','drink','NO_SIGN','you','book','drink','NO_SIGN'],
            'fingerspelling':['J','Z','JAZZ','BEE','ANNA','AZZ','NO_SIGN','NO_SIGN']}[scope]
    return [dict(trial_id=f'trial_{i+1:02}',intended_label=label,task='idle' if label=='NO_SIGN' else scope,
        prompt='Keep hands relaxed; do not sign' if label=='NO_SIGN' else f'Perform ONE {scope} example: {label}',
        annotation_status='SELF_REPORTED_PROMPT_ONLY; execution and boundaries unverified') for i,label in enumerate(labels)]


def minimize(raw):
    result={k:raw[k].copy() for k in ('left_hand_landmarks','right_hand_landmarks','left_hand_present','right_hand_present',
        'pose_present','inference_ok','frame_indices','timestamps_ms')}
    result['pose_upper_landmarks']=raw['pose_landmarks'][:,POSE].copy()
    result['pose_indices']=POSE.copy();result['schema_version']=np.asarray(VERSION)
    return result


def inflate(minimal):
    if minimal['schema_version'].item()!=VERSION or not np.array_equal(minimal['pose_indices'],POSE):raise ValueError('Incompatible private raw8 schema')
    n=len(minimal['timestamps_ms']);upper=minimal['pose_upper_landmarks']
    if upper.shape!=(n,8,3) or upper.dtype!=np.float32 or not np.isfinite(upper).all():raise ValueError('Invalid observed body subset')
    raw={k:minimal[k].copy() for k in ('left_hand_landmarks','right_hand_landmarks','left_hand_present','right_hand_present',
        'pose_present','inference_ok','frame_indices','timestamps_ms')}
    raw['pose_landmarks']=np.zeros((n,33,3),np.float32)
    # Unobserved adapter positions are NEVER features or invented detections.
    raw['pose_landmarks'][:,POSE]=upper
    return raw


def save_json(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)


def collect(args):
    if not args.consent_landmarks or not re.fullmatch('[A-Za-z0-9_-]{2,32}',args.participant or ''):
        raise ValueError('Explicit consent to private landmark storage and a nonidentifying pseudonym are required')
    output=args.output.resolve();allowed=(ROOT/'dataset/phase3/private_geometry_trials').resolve()
    if not output.is_relative_to(allowed) or output.exists():raise ValueError('Use a NEW dataset/phase3/private_geometry_trials/<session> directory')
    import test_asl_citizen_webcam as app
    output.mkdir(parents=True);(output/'.gitignore').write_text('*\n')
    trials=plan(args.scope);rows=[];cap=detector=None;raw_rows=[];index=0;dimensions=None
    save_json(output/'session.json',dict(schema=VERSION,participant=args.participant,scope=args.scope,
        consent='Explicit --consent-landmarks; private local DEVELOPMENT only, no onward sharing or model training authorization inferred',
        privacy='21 points per hand plus observed pose11,12,13,14,15,16,23,24 only; no facial coordinates, images, video or audio persisted',
        intended_labels='self-reported prompts; not qualified ASL approval or boundary annotation',
        fps_max=args.fps,prompt_seconds=3,capture_seconds=6,initial_delay_seconds=args.start_delay,plan=trials))
    window='PRIVATE automatic labelled trials | Q abort | no media saved'
    origin=time.perf_counter();phase_start=None;phase='READY';clock=app.TimestampClock();last_inference=-1.
    def finish_trial(complete):
        nonlocal raw_rows
        trial=trials[index]
        record=dict(**trial,completed=complete,frames=len(raw_rows),source_dimensions=list(dimensions) if dimensions else None)
        if raw_rows:
            raw={k:np.asarray([r[1][k] for r in raw_rows]) for k in raw_rows[0][1]}
            raw.update(timestamps_ms=np.asarray([r[0] for r in raw_rows],np.int64),frame_indices=np.arange(len(raw_rows),dtype=np.int64),
                inference_ok=np.asarray([r[2] for r in raw_rows],np.bool_))
            data=minimize(raw);data.update(width=np.asarray(dimensions[0],np.int32),height=np.asarray(dimensions[1],np.int32))
            target=output/(trial['trial_id']+'.npz')
            with target.open('xb') as f:np.savez_compressed(f,**data)
            record.update(path=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                timestamps_strict=bool(np.all(np.diff(raw['timestamps_ms'])>0)),inference_errors=int((~raw['inference_ok']).sum()))
        rows.append(record);raw_rows=[]
    try:
        cap=app.open_camera(args.camera);detector=app.create_detector(ROOT/'models/holistic_landmarker.task')
        app.cv2.namedWindow(window,app.cv2.WINDOW_NORMAL);phase_start=time.perf_counter()
        while index<len(trials):
            ok,frame=cap.read();now=time.perf_counter()
            if not ok or frame is None:raise RuntimeError('Camera disconnected; partial trial remains unverified')
            h,w=frame.shape[:2]
            if dimensions is not None and dimensions!=(w,h):raise RuntimeError('Camera dimensions changed')
            dimensions=(w,h);elapsed=now-phase_start
            if phase=='READY' and elapsed>=args.start_delay:phase='PROMPT';phase_start=now;elapsed=0
            if phase=='PROMPT' and elapsed>=3:phase='CAPTURE';phase_start=now;elapsed=0
            if phase=='CAPTURE' and elapsed>=6:
                finish_trial(True);index+=1;phase='PROMPT';phase_start=now
                if index==len(trials):break
            if phase=='CAPTURE' and now-last_inference>=1/args.fps:
                t=clock.next((now-origin)*1000);last_inference=now
                try:packed=app.extract_frame(detector,frame,t);inference_ok=True
                except (ValueError,RuntimeError,app.cv2.error):packed=app.pack_result(None);inference_ok=False
                raw_rows.append((t,packed,inference_ok))
                if len(raw_rows)>240:raise RuntimeError('Bounded trial frame limit exceeded')
            preview=app.cv2.resize(frame,(960,round(h*960/w)));preview=app.cv2.copyMakeBorder(preview,160,0,0,0,app.cv2.BORDER_CONSTANT)
            duration=args.start_delay if phase=='READY' else (3 if phase=='PROMPT' else 6)
            lines=[f'{phase}: {max(0,duration-(time.perf_counter()-phase_start)):.1f}s | trial{index+1}/8 | Q abort',trials[index]['prompt'],
                'During CAPTURE: rest briefly, sign once, then hold hands visibly STILL and relax.',
                f'Frames {len(raw_rows)} | no video/images/face saved | intended labels UNVERIFIED']
            for i,line in enumerate(lines):app.cv2.putText(preview,line,(8,26+i*34),app.cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),1)
            app.cv2.imshow(window,preview)
            if app.cv2.waitKey(1)&255 in (ord('q'),ord('Q')) or app.cv2.getWindowProperty(window,app.cv2.WND_PROP_VISIBLE)<1:break
    finally:
        if raw_rows and index<len(trials):finish_trial(False)
        if cap is not None:cap.release()
        if detector is not None:detector.close()
        app.cv2.destroyAllWindows()
        save_json(output/'manifest.json',dict(schema=VERSION,trials=rows,completed=sum(r['completed'] for r in rows),
            intended_trial_count=8,source_dimensions=list(dimensions) if dimensions else None,
            status='SELF_REPORTED_DEVELOPMENT_ONLY; never independent evaluation or automatically training-eligible'))
    print(json.dumps(dict(output=str(output),completed=sum(r['completed'] for r in rows),media_saved=False,facial_coordinates_saved=False),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--collect',action='store_true');p.add_argument('--consent-landmarks',action='store_true')
    p.add_argument('--participant');p.add_argument('--output',type=Path);p.add_argument('--scope',choices=['words','fingerspelling'],default='words')
    p.add_argument('--camera',type=int,default=0);p.add_argument('--fps',type=float,default=15);p.add_argument('--start-delay',type=float,default=10)
    a=p.parse_args()
    if not 1<=a.fps<=30 or not 0<=a.start_delay<=30:raise ValueError('Invalid bounded cadence/countdown')
    if a.collect:
        if a.output is None:raise ValueError('--output required')
        collect(a)
    else:print(json.dumps(dict(plan=plan(a.scope),duration_seconds=72+a.start_delay,recordings_created=0),indent=2))
