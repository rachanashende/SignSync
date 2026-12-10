"""Phase2 labelled DEVELOPMENT trials. Never trains, reads TEST or saves images/landmarks.

--make-plan is offline; --collect requires explicit consent. --summarize reads
only these diagnostic JSONL logs. All output directories are new and local-only.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from uuid import uuid4

import numpy as np
from webcam_diagnostic_metrics import make_plan, feature_metrics, prediction_metrics, aggregate
from asl_recording_safety import readiness, validate_frames

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/evaluation/asl_citizen_phase2'
LABELS=ROOT/'handoff/isolated_word_v1/final_20261204_55a1/labels.json'
LABEL_SHA='3c319a5129d435a54dd9f5e0d99a17c29552bcd8a6b1488f8c815c254555329c'


def dump(path,data):
    with path.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,allow_nan=False)


def new_run(kind):
    path=BASE/(kind+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+uuid4().hex[:8])
    path.mkdir(parents=True,exist_ok=False)
    (path/'.gitignore').write_text('*\n',encoding='ascii')
    return path


def label_names():
    if hashlib.sha256(LABELS.read_bytes()).hexdigest()!=LABEL_SHA:raise ValueError('Frozen labels changed')
    return json.loads(LABELS.read_text())['index_to_class']


def csv_rows(path,rows):
    if not rows:return
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with path.open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def validate_plan(plan,names):
    rows=plan['trials']
    if not rows or len({r['trial_id'] for r in rows})!=len(rows):raise ValueError('Empty/duplicate plan IDs')
    from webcam_diagnostic_metrics import CONDITIONS
    for row in rows:
        idle=row['condition'] in ('idle_nohands','idle_visiblehands')
        if row['condition'] not in CONDITIONS+('idle_nohands','idle_visiblehands'):
            raise ValueError('Unsupported condition')
        if (idle and row['intended_label']!='NO_SIGN') or (not idle and row['intended_label'] not in names):
            raise ValueError('Invalid intended label/condition')
    if plan['label_sha256']!=LABEL_SHA:raise ValueError('Plan label mapping differs')
    return rows


def summarize(rows,names,folder):
    keys=[(r['participant'],r['session_id'],r['trial_id']) for r in rows]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate diagnostic attempt identity')
    result=aggregate(rows,names)
    result['by_condition']={c:aggregate([r for r in rows if r['condition']==c],names)
                            for c in sorted({r['condition'] for r in rows})}
    result['by_participant']={s:aggregate([r for r in rows if r['participant']==s],names)
                             for s in sorted({r['participant'] for r in rows})}
    result['execution_review_counts']={s:sum(r.get('execution_review','unreviewed')==s for r in rows)
        for s in sorted({r.get('execution_review','unreviewed') for r in rows})}
    result['quality_slices_observational']={
        'either_coverage_below_50pct':aggregate([r for r in rows if r.get('either_coverage') is not None and r['either_coverage']<.5],names),
        'either_coverage_atleast_80pct':aggregate([r for r in rows if r.get('either_coverage') is not None and r['either_coverage']>=.8],names)}
    sensitivity=[]
    for row in rows:
        for probe in row.get('counterfactuals',[]):
            sensitivity.append(dict(participant=row['participant'],trial_id=row['trial_id'],intended_label=row['intended_label'],
                original_prediction=row.get('predicted_label'),**probe))
    csv_rows(folder/'counterfactual_sensitivity.csv',sensitivity)
    result['all_signers_attested_unseen']=bool(rows) and all(r['unseen_attestation'] for r in rows)
    # Cluster bootstrap over participant means, not independent-frame intervals.
    values=[v['intended_end_to_end_accuracy'] for v in result['by_participant'].values()
            if v['intended_end_to_end_accuracy'] is not None]
    result['participant_macro_accuracy_bootstrap95']=None
    if len(values)>=5:
        rng=np.random.default_rng(42)
        samples=np.mean(rng.choice(values,(2000,len(values)),replace=True),axis=1)
        result['participant_macro_accuracy_bootstrap95']=np.percentile(samples,[2.5,97.5]).tolist()
    dump(folder/'metrics.json',result)
    csv_rows(folder/'trials.csv',rows)
    confusion=[]
    for name in names:
        selected=[r for r in rows if r['intended_label']==name and r['condition']!='incomplete']
        confusion.append(dict(true_label=name,**{p:sum(r.get('accepted') and r.get('predicted_label')==p for r in selected) for p in names},
                              ABSTAIN=sum(not r.get('accepted') for r in selected)))
    csv_rows(folder/'confusion_with_abstentions.csv',confusion)
    paired=[]
    for row in rows:
        if row['condition']=='baseline':continue
        controls=[b for b in rows if b['participant']==row['participant'] and b['session_id']==row['session_id']
                  and b['pair_id']==row['pair_id'] and b['condition']=='baseline']
        if len(controls)==1:
            control=controls[0]
            paired.append(dict(participant=row['participant'],pair_id=row['pair_id'],condition=row['condition'],
                accepted_correct_delta=int(bool(row.get('accepted_correct')))-int(bool(control.get('accepted_correct'))),
                either_coverage_delta=(row['either_coverage']-control['either_coverage']
                    if 'either_coverage' in row and 'either_coverage' in control else None)))
    csv_rows(folder/'paired_condition_deltas.csv',paired)
    text=['# Phase2 DEVELOPMENT diagnostics', '',json.dumps(result,indent=2),
          '', 'Intended labels/self-reports are not independent expert sign verification. Invalid/abstained signed trials remain in end-to-end denominators. Incomplete and idle are separate negative controls. Missing classes preclude a 40-class accuracy claim. Rates with no annotated-visible denominator are null, not zero.',
          'Paired differences are available only with a same-session baseline for that participant/pair. Repetitions, fatigue and annotation lag can confound physical interventions. Counterfactuals measure this model sensitivity, not a proven real-world cause. No threshold tuning, retraining or held-out TEST use.',
          'Bootstrap requires at least five participant clusters and is descriptive development evidence. The all-unseen field is user attestation only, not verified identity matching. Pseudonymous participants must never later become final held-out evaluators after their data guides improvements.']
    (folder/'diagnostic_report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    return result


def counterfactuals(app,buffer,model,names,reference,annotations,intended=None):
    """In-memory interventions only; no altered examples enter training/production."""
    from copy import deepcopy
    outputs=[]
    for kind in ('translate_xy','scale_xy','uniform_time_x2','decimate2','missing_left','missing_right','active_only'):
        changed=app.LandmarkBuffer(1000,1000)
        for i,(timestamp,frame,ok) in enumerate(buffer.frames):
            if kind=='decimate2' and i%2:continue
            if kind=='active_only' and annotations[i]['active'] is not True:continue
            frame=deepcopy(frame)
            for group in ('left_hand','right_hand','pose'):
                if kind=='missing_'+group.replace('_hand',''):
                    frame[group+'_landmarks'][:]=0;frame[group+'_present']=False
                if frame[group+'_present'] and kind in ('translate_xy','scale_xy'):
                    xy=frame[group+'_landmarks'][:,:2]
                    xy[:]=xy+[.1,0] if kind=='translate_xy' else (xy-.5)*.8+.5
            changed.append(timestamp*2 if kind=='uniform_time_x2' else timestamp,frame,ok)
        if not changed.frames:
            outputs.append(dict(intervention=kind,status='NO_ANNOTATED_ACTIVE_FRAMES'));continue
        try:
            batch,slots,_=app.convert_recording(changed)
            probs=model(batch,training=False).numpy();app.validate_probabilities(probs,1)
            target=names.index(intended) if intended in names else None
            outputs.append(dict(intervention=kind,status='DIAGNOSTIC_ONLY',
                max_feature_delta=float(np.max(np.abs(batch-reference['batch']))),
                max_probability_delta=float(np.max(np.abs(probs-reference['probabilities']))),
                intended_probability_delta=float(probs[0,target]-reference['probabilities'][0,target]) if target is not None else None,
                predicted_label=names[int(probs.argmax())],slots=slots.tolist()))
        except (ValueError,RuntimeError,app.tf.errors.OpError) as error:
            outputs.append(dict(intervention=kind,status='ERROR',error=str(error)))
    return outputs


def normalize_key(code):
    """HighGUI returns ASCII character codes; Shift/Caps Lock must not disable controls."""
    if code in (-1,255) or not 0 <= code < 128:return None
    return ord(chr(code).lower())


def diagnostic_preview(app,frame,packed,pose,state,trial,number,total,count,duration,notice,result,annotation,show):
    image=frame.copy()
    if show:app.draw_skeleton(image,packed,pose)
    image=app.cv2.resize(image,(960,round(image.shape[0]*960/image.shape[1])))
    image=app.cv2.copyMakeBorder(image,235,0,0,0,app.cv2.BORDER_CONSTANT,value=(22,22,22))
    colors={'READY':(90,220,90),'RECORDING':(60,80,255),'PROCESSING':(0,220,255),'REVIEW':(255,200,90)}
    action={'READY':'Click THIS preview, then R to record. N skips (logged).',
            'RECORDING':'Perform ONE sign, then S to stop. R does not restart.',
            'PROCESSING':'Please wait. Processing does not capture recording frames.',
            'REVIEW':'Review sign execution: A performed correctly / U unsure / X invalid. N saves + next.'}[state]
    lines=[f'{state}  |  Trial {number}/{total}: {trial["intended_label"]} / {trial["condition"]}',
           f'Captured: {count} frames | {duration:.2f}s | Q quit | L skeleton',action,notice,
           f'Observer: B active / E rest; 1 left / 2 right visible: {annotation}',
           'EXPERIMENTAL: no trained idle class. No images, video or landmarks saved.']
    if result is not None:
        prediction=result.get('predicted_label','NO PREDICTION')
        score=result.get('confidence')
        lines.append(f'{prediction}'+(f' ({score:.1%}, uncalibrated)' if score is not None else '')+
                     f' | {result.get("status")} | review: {result.get("execution_review","unreviewed")}')
    for i,line in enumerate(lines):
        app.cv2.putText(image,line[:125],(12,32+i*29),app.cv2.FONT_HERSHEY_SIMPLEX,
                       .72 if i==0 else .52,colors[state] if i==0 else (245,245,245),2 if i==0 else 1,app.cv2.LINE_AA)
    return image


def collect(args,plan,names,folder):
    import test_asl_citizen_webcam as app  # Reuse actual extraction/normalization, no parallel schema.
    model,actual_names,task,smoke=app.load_assets()
    if actual_names!=names:raise ValueError('Model label order mismatch')
    selected=validate_plan(plan,names)[args.start_index:args.start_index+args.limit]
    if not selected:raise ValueError('No trials selected')
    ui_smoke=getattr(args,'ui_smoke_test',False)
    dump(folder/'session_config.json',dict(mode='UI_SMOKE_NOT_ACCURACY_DATA' if ui_smoke else 'LABELLED_DEVELOPMENT',
        participant=args.participant,unseen_attestation=args.unseen_signer_attestation,
        consent='Explicit local labelled metrics only; no video/images/landmarks saved; team-only',
        plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(),threshold=args.threshold,
        min_frames=8,min_seconds=.5,model_sha256=app.EXPECTED_SHA256,model_smoke=smoke,
        annotation_source='observer_keys' if args.observer else 'signer_keys_not_independent',
        counterfactuals=args.counterfactuals,lighting=args.lighting,selected_trial_ids=[r['trial_id'] for r in selected],
        versions=dict(python=sys.version,numpy=np.__version__,mediapipe=app.mp.__version__,tensorflow=app.tf.__version__,opencv=app.cv2.__version__)))
    rows=[];capture=None;detector=None;current=None;last_stopped=None
    annotations=[];activity=None;left=None;right=None;index=0;show=True;pending_key=None
    state='READY';notice='Focus this preview window, not the terminal. Both R and r work.'
    clock=app.TimestampClock();origin=time.perf_counter();extract_times=[];read_times=[]
    window='Phase2 PRIVATE labelled development diagnostics'
    with (folder/('ui_smoke_attempts.jsonl' if ui_smoke else 'trials.jsonl')).open('x',encoding='utf-8') as log, (folder/'ui_events.jsonl').open('x',encoding='utf-8') as events:
        ui_started=time.perf_counter()
        def trace(event,**extra):
            data=dict(event=event,state=state,elapsed_ms=(time.perf_counter()-ui_started)*1000,
                      captured_frames=len(current.frames) if current is not None else (last_stopped or {}).get('frames',0),**extra)
            events.write(json.dumps(data,allow_nan=False)+'\n');events.flush()
        def transition(new_state,message):
            nonlocal state,notice
            state=new_state;notice=message;trace('state_changed')
            print(f'UI_STATE={state}: {message}',flush=True)
        def present(frame,packed,display,pump=False):
            count=len(current.frames) if current is not None else (last_stopped or {}).get('frames',0)
            duration=current.duration if current is not None else (last_stopped or {}).get('duration_s',0.)
            preview=diagnostic_preview(app,frame,packed,getattr(display[0],'pose_landmarks',None) if display else None,
                state,trial,index+1,len(selected),count,duration,notice,last_stopped,(activity,left,right),show)
            app.cv2.setWindowTitle(window,f'ASL diagnostics | {state} | {count} frames')
            app.cv2.imshow(window,preview)
            if pump:
                raw=app.cv2.waitKey(1);key=normalize_key(raw)
                if key is not None and chr(key) in 'qrlbesauxn12':trace('command_during_processing',raw_code=raw,command=chr(key))
                return key
            return None
        def persist(row):
            rows.append(row)
            saved={k:row.get(k) for k in ('trial_id','status','frames','model_ms','stop_to_preview_ms')} if ui_smoke else row
            log.write(json.dumps(saved,allow_nan=False)+'\n');log.flush();os.fsync(log.fileno())
        try:
            capture=app.open_camera(args.camera);detector=app.create_detector(task)
            app.cv2.namedWindow(window,app.cv2.WINDOW_NORMAL)
            trace('window_opened')
            while index<len(selected):
                if ui_smoke and time.perf_counter()-ui_started >= getattr(args,'ui_smoke_seconds',120):
                    trace('smoke_timeout');break
                trial=selected[index]
                t=time.perf_counter();ok,frame=capture.read();arrival=time.perf_counter()
                read_ms=(arrival-t)*1000
                if not ok or frame is None or frame.size==0:raise RuntimeError('Camera disconnected; partial trial not inferred')
                timestamp=clock.next((arrival-origin)*1000);t=time.perf_counter()
                display=[]
                try:packed=app.extract_frame(detector,frame,timestamp,display);inference=True
                except (ValueError,RuntimeError,AttributeError,app.cv2.error):packed=app.pack_result(None);inference=False
                extraction_ms=(time.perf_counter()-t)*1000
                if current is not None:
                    current.append(timestamp,packed,inference)
                    annotations.append(dict(active=activity,left=left,right=right))
                    extract_times.append(extraction_ms);read_times.append(read_ms)
                    if current.truncated:
                        last_stopped=dict(**trial,participant=args.participant,session_id=folder.name,unseen_attestation=args.unseen_signer_attestation,
                            status='INVALID_OVER_LIMIT',frames=len(current.frames),accepted=False,execution_review='unreviewed')
                        current=None;annotations=[]
                        transition('REVIEW','Recording exceeded its limit. X can mark invalid; N saves and advances.')
                present(frame,packed,display)
                raw=pending_key;pending_key=None
                if raw is None:raw=app.cv2.waitKey(1)
                key=normalize_key(raw)
                if key is not None and chr(key) in 'qrlbesauxn12':trace('command_received',raw_code=raw,command=chr(key))
                if key==ord('q') or app.cv2.getWindowProperty(window,app.cv2.WND_PROP_VISIBLE)<1:break
                if key==ord('l'):show=not show
                if key in (ord('b'),ord('e')):activity=key==ord('b')
                if key==ord('1'):left={None:True,True:False,False:None}[left]
                if key==ord('2'):right={None:True,True:False,False:None}[right]
                if key==ord('r'):
                    if state!='READY':
                        notice='Already recording: use S.' if state=='RECORDING' else 'Review sign execution, then N for the next trial. R cannot discard this attempt.'
                        trace('command_blocked',command='r');continue
                    transition('PROCESSING','R received. Resetting Holistic tracking; recording starts shortly.')
                    busy_key=present(frame,packed,display,pump=True)
                    if busy_key==ord('q'):break
                    current=app.LandmarkBuffer();annotations=[];activity=left=right=None;extract_times=[];read_times=[]
                    detector.close();detector=None
                    detector=app.create_detector(task);clock=app.TimestampClock();origin=time.perf_counter()
                    transition('RECORDING','Recording started. Frame count should increase; perform one sign, then S.')
                    present(frame,packed,display)
                if key==ord('s') and current is not None:
                    stop_started=time.perf_counter()
                    transition('PROCESSING','S received. Sealing the recording and computing the result...')
                    busy_key=present(frame,packed,display,pump=True)
                    if busy_key==ord('q'):break
                    row=dict(**trial,participant=args.participant,session_id=folder.name,unseen_attestation=args.unseen_signer_attestation,
                             status='UNPREDICTED',accepted=False,execution_review='unreviewed',threshold=args.threshold)
                    try:
                        validate_frames(current);reason=readiness(current)
                        batch,slots,stats=app.convert_recording(current)
                        row.update(feature_metrics(current,batch,slots,stats,annotations),ready_reason=reason,
                                   conversion_ms=(time.perf_counter()-stop_started)*1000,
                                   camera_read_p50_ms=float(np.percentile(read_times,50)),camera_read_p95_ms=float(np.percentile(read_times,95)),
                                   extraction_p50_ms=float(np.percentile(extract_times,50)),extraction_p95_ms=float(np.percentile(extract_times,95)))
                        # Only deliberate idle/incomplete controls may inspect structurally valid but unready input in shadow mode.
                        if not reason or trial['intended_label']=='NO_SIGN' or trial['condition']=='incomplete':
                            t=time.perf_counter();p=model(batch,training=False).numpy();row['model_ms']=(time.perf_counter()-t)*1000
                            row.update(prediction_metrics(p,names,trial['intended_label'],not reason,args.threshold))
                            row['status']='READY_CANDIDATE' if not reason else 'SHADOW_ONLY_UI_ABSTAINS'
                            row['probabilities']=p[0].tolist()
                            reference=dict(batch=batch,probabilities=p)
                        else:row['status']='BLOCKED_NOT_READY'
                    except (ValueError,RuntimeError,app.tf.errors.OpError) as error:
                        row.update(status='INVALID_OR_INFERENCE_ERROR',error=str(error),accepted=False)
                    last_stopped=row;sealed=current;sealed_annotations=annotations;current=None
                    transition('REVIEW',row.get('ready_reason') or 'Result computed. A/U/X records your review; N saves and advances.')
                    present(frame,packed,display)
                    post_key=app.cv2.waitKey(1)
                    pending_key=post_key if normalize_key(post_key) is not None else None
                    row['stop_to_preview_ms']=(time.perf_counter()-stop_started)*1000
                    trace('recording_stopped',model_executed='model_ms' in row)
                elif key==ord('s'):
                    notice='No recording to stop. Press R in READY, or N after review.'
                if key in (ord('a'),ord('u'),ord('x')) and last_stopped is not None:
                    last_stopped['execution_review']={ord('a'):'self_report_correct',ord('u'):'uncertain',ord('x'):'self_report_invalid'}[key]
                if key==ord('n'):
                    if last_stopped is not None:
                        if args.counterfactuals and last_stopped.get('probabilities'):
                            transition('PROCESSING','Running the optional sensitivity probes; please wait...')
                            busy_key=present(frame,packed,display,pump=True)
                            if busy_key==ord('q'):break
                            last_stopped['counterfactuals']=counterfactuals(app,sealed,model,names,reference,sealed_annotations,last_stopped['intended_label'])
                        persist(last_stopped)
                    else:
                        persist(dict(**trial,participant=args.participant,session_id=folder.name,unseen_attestation=args.unseen_signer_attestation,
                                     status='SKIPPED_OR_ABORTED',accepted=False,execution_review='unreviewed'))
                    current=None;last_stopped=None;index+=1
                    transition('READY','Next trial. Click this preview and press R when ready.')
        finally:
            if last_stopped is not None:persist(last_stopped)
            elif current is not None:
                persist(dict(**selected[index],participant=args.participant,session_id=folder.name,unseen_attestation=args.unseen_signer_attestation,
                    status='ABORTED',accepted=False,execution_review='unreviewed'))
            if capture is not None:capture.release()
            if detector is not None:detector.close()
            app.cv2.destroyAllWindows()
            dump(folder/'collection_progress.json',dict(completed_trial_ids=[r['trial_id'] for r in rows],
                not_attempted_trial_ids=[r['trial_id'] for r in selected if r['trial_id'] not in {a['trial_id'] for a in rows}],
                resources_released=True,raw_arrays_saved=False))
            if ui_smoke:
                dump(folder/'ui_smoke_summary.json',dict(mode='UI_WORKFLOW_ONLY_NOT_ACCURACY_DATA',
                    attempts=len(rows),camera_opened=capture is not None,model_executions=sum('model_ms' in r for r in rows),
                    frame_counts=[r.get('frames',0) for r in rows],resources_released=True,recordings_saved=False))
            else:summarize(rows,names,folder)
    return rows


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--make-plan',action='store_true');mode.add_argument('--collect',action='store_true')
    mode.add_argument('--summarize',type=Path)
    p.add_argument('--labels',nargs='+',default=['book','drink','computer','before','help','yes'])
    p.add_argument('--conditions',nargs='+',default=None)
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--plan',type=Path);p.add_argument('--participant');p.add_argument('--consent',action='store_true')
    p.add_argument('--unseen-signer-attestation',action='store_true');p.add_argument('--observer',action='store_true')
    p.add_argument('--counterfactuals',action='store_true');p.add_argument('--camera',type=int,default=0)
    p.add_argument('--ui-smoke-test',action='store_true',help='Separate bounded camera UI test; excludes outcomes from diagnostic accuracy logs')
    p.add_argument('--ui-smoke-seconds',type=float,default=120.)
    p.add_argument('--start-index',type=int,default=0);p.add_argument('--limit',type=int,default=10)
    p.add_argument('--threshold',type=float,default=.6);p.add_argument('--lighting',choices=['normal','dim','backlit'],default='normal')
    args=p.parse_args(argv);names=label_names()
    if args.repeats<1 or args.limit<1 or args.start_index<0 or args.camera<0 or not 0<=args.threshold<=1:
        p.error('Invalid repeat/limit/start/camera/threshold')
    if args.collect and (not args.plan or not args.consent or not re.fullmatch(r'S\d{2,3}',args.participant or '')):
        p.error('Collection needs --plan, --consent and stable pseudonym --participant S01 (no real names)')
    if args.ui_smoke_test and (not args.collect or not np.isfinite(args.ui_smoke_seconds) or not 1<=args.ui_smoke_seconds<=180):
        p.error('--ui-smoke-test requires --collect and ui-smoke-seconds in1..180')
    if args.make_plan and any(x not in names for x in args.labels):p.error('Use exact frozen vocabulary')
    folder=new_run('plan' if args.make_plan else 'ui_smoke' if args.ui_smoke_test else 'collection' if args.collect else 'analysis')
    print('OUTPUT_DIR='+str(folder),flush=True)
    if args.make_plan:
        plan=dict(version='phase2-labelled-dev-v1',seed=args.seed,label_sha256=LABEL_SHA,
            trials=make_plan(args.labels,args.repeats,args.seed,args.conditions))
        dump(folder/'plan.json',plan);csv_rows(folder/'plan.csv',plan['trials'])
    elif args.collect:
        plan=json.loads(args.plan.read_text());validate_plan(plan,names);collect(args,plan,names,folder)
    else:
        files=sorted(args.summarize.rglob('trials.jsonl'))
        if not files:raise ValueError('No genuine diagnostic logs found; nothing to estimate')
        rows=[json.loads(line) for file in files for line in file.read_text().splitlines() if line.strip()]
        summarize(rows,names,folder)
    return 0


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,RuntimeError,KeyboardInterrupt) as error:
        print('Stopped: '+str(error),file=sys.stderr);sys.exit(1)
