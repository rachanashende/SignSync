"""Private labelled DEVELOPMENT validation of the experimental471-feature model.

--make-plan/--smoke-test are offline. --collect additionally requires explicit
metrics consent and a pseudonym. Never save camera pixels or landmark arrays.
"""
import argparse
import json
from pathlib import Path
import re,time
import numpy as np
import phase4_word_ablation as w
import word_geometry_motion as geometry
from asl_recording_safety import readiness,validate_frames
from webcam_diagnostic_metrics import make_plan,prediction_metrics,aggregate

ROOT=w.ROOT
DEFAULT_CONFIG=ROOT/'results/evaluation/phase4_refinement/run_20261206_v1/webcam_candidate.json'


def load_candidate(config_path):
    config=json.loads(config_path.read_text())
    for path,digest in config['pins'].items():
        if w.sha(Path(path))!=digest:raise ValueError('Candidate artifact/source changed: '+path)
    model=w.tf.keras.models.load_model(config['model'],compile=False)
    labels=json.loads(Path(config['labels']).read_text());names=labels['index_to_class']
    scale=np.load(config['scale'],allow_pickle=False)
    if model.input_shape!=(None,60,471) or model.output_shape!=(None,40) or len(names)!=40 or labels['class_to_index']!={name:i for i,name in enumerate(names)}:raise ValueError('Candidate interface/order mismatch')
    if scale.shape!=(454,) or scale.dtype!=np.float32 or not np.isfinite(scale).all() or not np.all(scale>0):raise ValueError('Invalid TRAIN-fitted scale')
    return model,names,scale,config


def convert_buffer(buffer,width,height,scale):
    if buffer.truncated or not buffer.frames:raise ValueError('Empty/truncated recording')
    validate_frames(buffer);frames=list(buffer.frames)
    raw={key:np.asarray([packed[key] for timestamp,packed,ok in frames]) for key in frames[0][1]}
    raw.update(timestamps_ms=np.asarray([timestamp for timestamp,packed,ok in frames],np.int64),
        frame_indices=np.arange(len(frames),dtype=np.int64),inference_ok=np.asarray([ok for timestamp,packed,ok in frames],np.bool_))
    geo=geometry.convert(raw,width,height)
    return w.pack(geo,scale,static=True)[None],geo


def plan_trials(names):
    rows=make_plan(names,repeats=2,seed=42,conditions=('baseline',))
    for label in ('like','you','drink','book','name','work'):
        for condition in ('near','far','fast','slow'):
            rows.append(dict(trial_id=f't{len(rows)+1:04}',pair_id=label+'_sensitivity',intended_label=label,condition=condition,repetition=1))
    return rows


def summarize(rows,names):
    signed=[r for r in rows if r['intended_label'] in names]
    result=aggregate(rows,names)
    result.update(raw_all_attempts_accuracy=sum(bool(r.get('raw_correct')) for r in signed)/len(signed) if signed else None,
        raw_predicted_only_accuracy=np.mean([r['raw_correct'] for r in signed if 'raw_correct' in r]) if any('raw_correct' in r for r in signed) else None,
        execution_reviews={value:sum(r.get('execution_review')==value for r in rows) for value in ('self_report_correct','uncertain','self_report_invalid','unreviewed')},
        scope='LABELLED_DEVELOPMENT; not independent acceptance; no participant identity or ASL execution independently verified')
    return result


def smoke(config_path,output):
    model,names,scale,config=load_candidate(config_path)
    row=next(r for r in json.loads((w.DATA/'manifest.json').read_text()) if r['split']=='train')
    with np.load(ROOT/row['feature_path'],allow_pickle=False) as f:z={key:f[key] for key in f.files}
    x=w.pack(z,scale,static=True)[None];p=w.probabilities(model,x)
    result=dict(scope='TRAIN fixture smoke only; camera NOT opened',input_shape=list(x.shape),output_shape=list(p.shape),
        predicted=names[int(p[0].argmax())],confidence=float(p.max()),model_sha256=config['pins'][config['model']])
    output.mkdir(parents=True,exist_ok=False);w.write(output/'smoke.json',result);return result


def collect(args):
    if not args.consent_metrics or not re.fullmatch('[A-Za-z0-9_-]{2,32}',args.participant or ''):raise ValueError('Explicit metrics consent and a nonidentifying pseudonym required')
    import test_asl_citizen_webcam as app
    model,names,scale,config=load_candidate(args.candidate);plan=json.loads(args.plan.read_text())
    if plan['candidate_sha256']!=w.sha(args.candidate):raise ValueError('Plan was made for a different candidate')
    selected=plan['trials'][args.start_index:args.start_index+args.limit]
    if not selected:raise ValueError('No planned trials')
    args.output.mkdir(parents=True,exist_ok=False);(args.output/'.gitignore').write_text('*\n')
    w.write(args.output/'session_config.json',dict(participant=args.participant,unseen_attestation=args.unseen_attestation,
        candidate_sha256=w.sha(args.candidate),plan_sha256=w.sha(args.plan),threshold=args.threshold,scope='DEVELOPMENT_ONLY',
        privacy='metrics only; no frames/video/landmarks persisted; private team',model=config['model']))
    cap=detector=None;buffer=None;row=None;rows=[];index=0;state='READY';show=True;dimensions=None
    clock=app.TimestampClock();origin=time.perf_counter();extract_times=[]
    window='EXPERIMENTAL471 labelled DEVELOPMENT; no media saved'
    try:
        cap=app.open_camera(args.camera);detector=app.create_detector(ROOT/'models/holistic_landmarker.task');app.cv2.namedWindow(window,app.cv2.WINDOW_NORMAL)
        with (args.output/'trials.jsonl').open('x',encoding='utf-8') as log:
            while index<len(selected):
                trial=selected[index];ok,frame=cap.read()
                if not ok or frame is None:raise RuntimeError('Camera disconnected; no partial prediction')
                timestamp=clock.next((time.perf_counter()-origin)*1000);started=time.perf_counter();display=[]
                try:packed=app.extract_frame(detector,frame,timestamp,display);inference_ok=True
                except (ValueError,RuntimeError,app.cv2.error):packed=app.pack_result(None);inference_ok=False
                elapsed=(time.perf_counter()-started)*1000;h,width=frame.shape[:2]
                if buffer is not None:
                    if dimensions!=(width,h):raise RuntimeError('Camera dimensions changed mid-recording')
                    buffer.append(timestamp,packed,inference_ok);extract_times.append(elapsed)
                    if buffer.truncated:
                        row=dict(**trial,participant=args.participant,session_id=args.output.name,status='INVALID_OVER_LIMIT',accepted=False,
                            execution_review='unreviewed',frames=len(buffer.frames));buffer=None;state='REVIEW'
                preview=frame.copy()
                if show:app.draw_skeleton(preview,packed,getattr(display[0],'pose_landmarks',None) if display else None)
                if args.mirror_preview:preview=app.cv2.flip(preview,1)
                preview=app.cv2.resize(preview,(960,round(h*960/width)));preview=app.cv2.copyMakeBorder(preview,190,0,0,0,app.cv2.BORDER_CONSTANT)
                lines=[f'{state} {index+1}/{len(selected)}: {trial["intended_label"]} / {trial["condition"]}',
                    'R record | S stop | A/U/X self-review | N save+next | Q quit | L overlay',
                    f'Frames: {len(buffer.frames) if buffer is not None else (row or {}).get("frames",0)}; inference UNMIRRORED; display mirror={args.mirror_preview}',
                    'EXPERIMENTAL; no idle class; uncalibrated scores; metrics only; development data',
                    f'Result: {(row or {}).get("predicted_label","none")} {(row or {}).get("status","")} review={(row or {}).get("execution_review","")}']
                for i,line in enumerate(lines):app.cv2.putText(preview,line[:120],(10,30+i*32),app.cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),1)
                app.cv2.imshow(window,preview);raw=app.cv2.waitKey(1);key=raw&255
                if row is not None and '_stop_started' in row:row['stop_to_preview_ms']=(time.perf_counter()-row.pop('_stop_started'))*1000
                if ord('A')<=key<=ord('Z'):key+=32
                if key==ord('q') or app.cv2.getWindowProperty(window,app.cv2.WND_PROP_VISIBLE)<1:break
                if key==ord('l'):show=not show
                if key==ord('r') and state=='READY':
                    state='PROCESSING';app.cv2.putText(preview,'PROCESSING: resetting detector',(10,175),app.cv2.FONT_HERSHEY_SIMPLEX,.55,(0,220,255),1)
                    app.cv2.imshow(window,preview);app.cv2.waitKey(1)
                    detector.close();detector=app.create_detector(ROOT/'models/holistic_landmarker.task')
                    clock=app.TimestampClock();origin=time.perf_counter();buffer=app.LandmarkBuffer();dimensions=(width,h);extract_times=[];row=None;state='RECORDING'
                    print('RECORDING: perform one complete sign, then S',flush=True)
                if key==ord('s') and state=='RECORDING':
                    state='PROCESSING';started=time.perf_counter();row=dict(**trial,participant=args.participant,session_id=args.output.name,accepted=False,
                        unseen_attestation=args.unseen_attestation,status='UNPREDICTED',execution_review='unreviewed',frames=len(buffer.frames))
                    app.cv2.putText(preview,'PROCESSING: computing result',(10,175),app.cv2.FONT_HERSHEY_SIMPLEX,.55,(0,220,255),1);app.cv2.imshow(window,preview);app.cv2.waitKey(1)
                    try:
                        reason=readiness(buffer);batch,geo=convert_buffer(buffer,*dimensions,scale)
                        if not geo['hand_geometry_valid'].any() and trial['intended_label']!='NO_SIGN':reason=reason or 'No valid hand geometry'
                        row.update(ready_reason=reason,either_coverage=float(geo['hand_geometry_valid'].any(1).mean()),
                            extraction_p95_ms=float(np.quantile(extract_times,.95)),padding_rows=int((batch[0,:,-1]==0).sum()))
                        if not reason or trial['intended_label']=='NO_SIGN':
                            before=time.perf_counter();p=w.probabilities(model,batch);row['model_ms']=(time.perf_counter()-before)*1000
                            row.update(prediction_metrics(p,names,trial['intended_label'],not reason,args.threshold));row['probabilities']=p[0].tolist()
                            row['status']='READY_CANDIDATE' if not reason else 'SHADOW_ONLY_ABSTAINS'
                        else:row['status']='BLOCKED_NOT_READY'
                    except (ValueError,RuntimeError,w.tf.errors.OpError) as error:row.update(status='INVALID_OR_INFERENCE_ERROR',error=str(error))
                    row['stop_to_compute_ms']=(time.perf_counter()-started)*1000;row['_stop_started']=started;buffer=None;state='REVIEW'
                if key in (ord('a'),ord('u'),ord('x')) and state=='REVIEW':row['execution_review']={ord('a'):'self_report_correct',ord('u'):'uncertain',ord('x'):'self_report_invalid'}[key]
                if key==ord('n') and state in ('READY','REVIEW'):
                    if row is None:row=dict(**trial,participant=args.participant,session_id=args.output.name,status='SKIPPED',accepted=False,execution_review='unreviewed')
                    log.write(json.dumps(row,allow_nan=False)+'\n');log.flush();rows.append(row);index+=1;row=None;state='READY'
    finally:
        if cap is not None:cap.release()
        if detector is not None:detector.close()
        app.cv2.destroyAllWindows()
        if row is None and buffer is not None:
            row=dict(**selected[index],participant=args.participant,session_id=args.output.name,status='INTERRUPTED_RECORDING',accepted=False,execution_review='unreviewed',frames=len(buffer.frames))
        if row is not None:
            row.pop('_stop_started',None);w.write(args.output/'interrupted_trial.json',row);rows.append(row)
        if args.output.exists():w.write(args.output/'summary.json',summarize(rows,names))


def main():
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--make-plan',action='store_true');mode.add_argument('--smoke-test',action='store_true');mode.add_argument('--collect',action='store_true')
    p.add_argument('--candidate',type=Path,default=DEFAULT_CONFIG);p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path)
    p.add_argument('--participant');p.add_argument('--unseen-attestation',action='store_true');p.add_argument('--consent-metrics',action='store_true')
    p.add_argument('--camera',type=int,default=0);p.add_argument('--start-index',type=int,default=0);p.add_argument('--limit',type=int,default=6)
    p.add_argument('--threshold',type=float,default=.6);p.add_argument('--mirror-preview',action='store_true');a=p.parse_args()
    if not 0<=a.threshold<=1 or a.limit<1:raise ValueError('Invalid threshold/limit')
    if a.make_plan:
        config=json.loads(a.candidate.read_text());names=json.loads(Path(config['labels']).read_text())['index_to_class']
        a.output.mkdir(parents=True,exist_ok=False);w.write(a.output/'plan.json',dict(scope='LABELLED_DEVELOPMENT_NOT_INDEPENDENT_ACCEPTANCE',
            candidate_sha256=w.sha(a.candidate),trials=plan_trials(names),recordings_created=0,media_saved=False))
    elif a.smoke_test:print(json.dumps(smoke(a.candidate,a.output),indent=2))
    else:
        if a.plan is None:raise ValueError('--plan required for collection')
        collect(a)


if __name__=='__main__':main()
