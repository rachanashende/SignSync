"""Fast guided TRAIN -> frozen practice -> randomized exam; private raw8 only.

R/Space record, S stop. TRAIN Y=performed prompt, X=unsure. After fitting,
Y/X judge the raw prediction regardless of automatic acceptance. N next, Q quit.
Practice retries allowed; exam first attempts only. No video/images/face saved.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import time
from uuid import uuid4
import numpy as np
from quick_six_core import CLASSES,VERSION,HINTS,make_plan,descriptor,fit,predict,summarize
from collect_geometry_trials import minimize
from word40_eval_core import atomic_json,sha

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'dataset/phase3/private_quick_six'


def make_payload(frames,width,height):
    raw={k:np.asarray([p[k] for t,p,ok in frames]) for k in frames[0][1]}
    raw.update(timestamps_ms=np.asarray([t for t,p,ok in frames],np.int64),frame_indices=np.arange(len(frames),dtype=np.int64),
        inference_ok=np.asarray([ok for t,p,ok in frames],bool))
    result=minimize(raw);result.update(width=np.asarray(width,np.int32),height=np.asarray(height,np.int32))
    return result


def presence_text(packed):
    return 'L '+str(bool(packed and packed['left_hand_present']))+' / R '+str(bool(packed and packed['right_hand_present']))


def next_index(plan,records):
    done={r['trial_id'] for r in records if r.get('advanced')}
    return next((i for i,t in enumerate(plan) if t['trial_id'] not in done),len(plan))


def initialize(folder):
    if folder.exists():raise FileExistsError('Existing trials preserved; use --resume')
    folder.mkdir(parents=True);(folder/'.gitignore').write_text('*\n');(folder/'records').mkdir()
    state=dict(version=VERSION,classes=CLASSES,plan=make_plan(),records=[],manual={},seed=73,countdown_seconds=2.,
        recording_budget_seconds=300.,threshold=.6,margin=.15,verified_asl=False,signer_group='owner_dev01',
        privacy='Private hands and eight body joints only. No video, images, audio, face coordinates or automatic transfer.',
        at_gesture='User: closed fist with circular rotation; palm orientation and location uncertain. PERSONALIZED AT_LOCATION, unverified ASL.',
        training_policy='Confirmed, quality-eligible TRAIN clips only. Model frozen before practice/exam; no fitting on Y/X exam judgments.',
        feature_contract='PERSONAL 1375 pooled sequence features; not interchangeable with frozen word/five-letter inputs')
    atomic_json(folder/'session.json',state);return state


def report(folder,state):
    result=summarize(state['records'],state['manual']);atomic_json(folder/'summary.json',result)
    with (folder/'exam_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['trial_id','expected','raw_prediction','confidence','automatic_accepted','raw_correct','manual_correct','status']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in state['records']:
            if r['phase']=='exam':writer.writerow(dict(trial_id=r['trial_id'],expected=r['expected'],raw_prediction=r.get('raw_prediction'),confidence=r.get('confidence'),
                automatic_accepted=r.get('automatic_accepted',False),raw_correct=r.get('raw_prediction')==r['expected'],
                manual_correct=state['manual'].get(r['record_id'],{}).get('correct'),status=r.get('status')))
    with (folder/'raw_confusion_matrix.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['expected']+CLASSES+['UNAVAILABLE']);writer.writeheader()
        writer.writerows(dict(expected=k,**v) for k,v in result['raw_confusion'].items())
    return result


def reuse_morning(folder,state):
    """Reuse the one confirmed prior TRAIN clip; never read practice/exam sources."""
    source=ROOT/'dataset/phase3/private_sentence_components/owner_20261209_v1'
    manifest=source/'manifest.json'
    if not manifest.exists():return
    previous=json.loads(manifest.read_text())
    candidates=[r for r in previous['records'] if r.get('split')=='train' and r.get('prompt')=='MORNING' and r.get('review_status')=='SELF_REPORTED_CONFIRMED' and r.get('complete')]
    if not candidates:return
    old=candidates[0];path=source/old['path']
    if sha(path)!=old['sha256']:raise ValueError('Previous MORNING capture changed; refusing reuse')
    with np.load(path,allow_pickle=False) as f:data={k:f[k] for k in f.files}
    value,quality=descriptor(data)
    if quality['either_hand_rate']<.5:return
    trial=next(t for t in state['plan'] if t['phase']=='train' and t['expected']=='MORNING')
    rid=trial['trial_id']+'_cached';target=folder/'records'/(rid+'.npz');cache=folder/'records'/(rid+'_descriptor.npy')
    with target.open('xb') as f:f.write(path.read_bytes())
    with cache.open('xb') as f:np.save(f,value,allow_pickle=False)
    state['records'].append(dict(trial,record_id=rid,advanced=True,complete=True,status='REUSED_TRAIN_ONLY',training_confirmed=True,
        quality_eligible=True,path=str(target.relative_to(folder)),sha256=sha(target),descriptor_path=str(cache.relative_to(folder)),descriptor_sha256=sha(cache),
        source_path=str(path),source_sha256=old['sha256'],verified_asl=False,**quality))
    atomic_json(folder/'session.json',state)
    print('Reused one confirmed MORNING TRAIN capture; original bytes preserved. One fewer capture required.',flush=True)


def train_cached(folder,state):
    eligible=[r for r in state['records'] if r['phase']=='train' and r.get('training_confirmed') is True and r.get('quality_eligible') is True]
    rows=[]
    for r in eligible:
        path=folder/r['descriptor_path']
        if sha(path)!=r['descriptor_sha256']:raise ValueError('Cached descriptor changed')
        rows.append(np.load(path,allow_pickle=False))
    if not rows:raise ValueError('No confirmed usable TRAIN captures. Retry training or resume; no exam will be fabricated.')
    model=fit(np.stack(rows),[CLASSES.index(r['expected']) for r in eligible]);path=folder/'model.npz'
    with path.open('xb') as f:np.savez_compressed(f,**model)
    frozen=dict(model_sha256=sha(path),trained_on_record_ids=[r['record_id'] for r in eligible],
        classes=CLASSES,supported_classes=[CLASSES[int(i)] for i in model['label_indices']],
        unsupported_classes=[name for i,name in enumerate(CLASSES) if i not in model['label_indices']],
        training_only=True,practice_exam_used=False,trained_clip_count=len(rows),verified_asl=False)
    atomic_json(folder/'model_freeze.json',frozen);return model


def run(folder,resume=False,camera=0):
    if folder.exists():
        if not resume:raise FileExistsError('Use --resume, or choose a NEW private_quick_six session')
        state=json.loads((folder/'session.json').read_text())
        if state['plan']!=make_plan() or state['classes']!=CLASSES:raise ValueError('Plan/class order mismatch')
    else:state=initialize(folder);reuse_morning(folder,state)
    for r in state['records']:
        if r.get('path') and sha(folder/r['path'])!=r['sha256']:raise ValueError('Existing capture changed')
    model=None
    if (folder/'model.npz').exists():
        if sha(folder/'model.npz')!=json.loads((folder/'model_freeze.json').read_text())['model_sha256']:raise ValueError('Frozen model changed')
        with np.load(folder/'model.npz',allow_pickle=False) as z:model={k:z[k] for k in z.files}
    plan=state['plan'];index=next_index(plan,state['records'])
    if index==len(plan):print(json.dumps(report(folder,state),indent=2));return
    cap=detector=None;packed=None;frames=[];dimensions=None;current=None;phase='READY';future=None
    for row in reversed(state['records']):
        if row['trial_id']==plan[index]['trial_id'] and not row.get('advanced') and (row.get('status')!='INTERRUPTED' or row['phase']=='exam'):current=row;phase='REVIEW';break
    last_sample=-1.;origin=time.perf_counter();phase_start=origin;notice='Study hint; R starts. No detected hands will never block recording.'
    lock=folder/'ACTIVE.lock'
    with lock.open('x') as f:f.write('One active quick-six session')
    def persist():atomic_json(folder/'session.json',state);report(folder,state)
    def finish_capture(complete=True):
        nonlocal frames,current,phase,notice
        trial=plan[index];attempt=1+sum(r['trial_id']==trial['trial_id'] for r in state['records'])
        if trial['phase']=='exam' and attempt>1:raise ValueError('Exam retry prohibited')
        rid=f'{trial["trial_id"]}_a{attempt:03}';current=dict(trial,record_id=rid,complete=complete,advanced=False,status='CAPTURED' if complete else 'INTERRUPTED',
            recorded_seconds=(frames[-1][0]-frames[0][0])/1000 if len(frames)>1 else 0.,automatic_accepted=False,raw_prediction=None,confidence=None)
        if frames:
            data=make_payload(frames,*dimensions);path=folder/'records'/(rid+'.npz')
            with path.open('xb') as f:np.savez_compressed(f,**data)
            current.update(path=str(path.relative_to(folder)),sha256=sha(path),frames=len(frames))
            try:
                value,quality=descriptor(data);cache=folder/'records'/(rid+'_descriptor.npy')
                with cache.open('xb') as f:np.save(f,value,allow_pickle=False)
                current.update(quality,descriptor_path=str(cache.relative_to(folder)),descriptor_sha256=sha(cache),
                    quality_eligible=bool(complete and (trial['expected'] in ('OTHER','IDLE') or quality['either_hand_rate']>=.5)))
                if model is not None:
                    current.update(predict(value,model))
                    if not current['quality_eligible']:current.update(automatic_accepted=False,status='REJECTED_LOW_TRACKING')
            except (ValueError,KeyError) as error:current.update(status='INVALID_CAPTURE',error=str(error),quality_eligible=False)
        state['records'].append(current);frames=[];persist();phase='REVIEW'
        notice='TRAIN: Y = performed shown prompt; X = unsure. N next.' if trial['phase']=='train' else 'Y/X = raw prediction correct/incorrect, regardless of REJECTED. N next.'
    import test_asl_citizen_webcam as app
    from diagnose_asl_webcam import normalize_key
    clock=app.TimestampClock();window='LIVE SIX SIGNS | R record | S stop | Y/X review | N next | Q quit'
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            cap=app.open_camera(camera);detector=app.create_detector(ROOT/'models/holistic_landmarker.task')
            app.cv2.namedWindow(window,app.cv2.WINDOW_NORMAL);app.cv2.resizeWindow(window,1200,850)
            print('QUICK SIX LIVE CAMERA OPEN: train -> fast cached fit -> practice -> randomized exam. R starts.',flush=True)
            while index<len(plan) and time.perf_counter()-origin<3600:
                ok,frame=cap.read();now=time.perf_counter()
                if not ok or frame is None:raise RuntimeError('Camera disconnected; existing captures retained')
                h,w=frame.shape[:2]
                if dimensions is not None and dimensions!=(w,h):raise RuntimeError('Camera dimensions changed')
                dimensions=(w,h);trial=plan[index]
                if trial['phase']!='train' and model is None and phase not in ('FITTING','TRAINING_BLOCKED'):
                    future=pool.submit(train_cached,folder,state);phase='FITTING';notice='One quick fit from cached TRAIN descriptors. No exam/practice labels used.'
                if future is not None and future.done():
                    try:model=future.result();phase='READY';notice='Model FROZEN. Raw predictions shown even when automatically rejected.'
                    except Exception as error:phase='TRAINING_BLOCKED';notice=str(error)
                    future=None
                if now-last_sample>=1/15:
                    t=clock.next((now-origin)*1000);last_sample=now
                    try:packed=app.extract_frame(detector,frame,t);infer_ok=True
                    except (ValueError,RuntimeError,app.cv2.error):packed=app.pack_result(None);infer_ok=False
                    if phase=='RECORDING':frames.append((t,packed,infer_ok))
                elapsed=now-phase_start
                if phase=='COUNTDOWN' and elapsed>=state['countdown_seconds']:phase='RECORDING';phase_start=now
                if phase=='RECORDING' and now-phase_start>=trial['seconds']:finish_capture()
                used=sum(r.get('recorded_seconds',0) for r in state['records']);active=(frames[-1][0]-frames[0][0])/1000 if len(frames)>1 else 0.
                if used+active>=state['recording_budget_seconds']:notice='300-second recording budget reached; all captured data preserved.';break
                preview=frame.copy()
                if packed is not None:app.draw_skeleton(preview,packed)
                preview=app.cv2.flip(preview,1);preview=app.cv2.resize(preview,(1200,round(h*1200/w)));preview=app.cv2.copyMakeBorder(preview,280,0,0,0,app.cv2.BORDER_CONSTANT)
                c=current.get('confidence') if current else None
                prediction=('RAW: '+str(current.get('raw_prediction') or 'UNAVAILABLE')+' | confidence '+(f'{c:.1%}' if c is not None else 'N/A')+
                    ' | AUTO '+('ACCEPTED' if current.get('automatic_accepted') else 'REJECTED')) if current and model is not None else 'New model not fitted yet. TRAIN Y/X reviews prompt execution, not a prediction.'
                count=len(frames) if phase!='REVIEW' else (current or {}).get('frames',0)
                countdown=max(0,state['countdown_seconds']-(now-phase_start));timer=max(0,now-phase_start)
                remaining=len(plan)-index;eta=remaining*(state['countdown_seconds']+3+3)
                hint=HINTS[trial['expected']]
                lines=[f'{trial["phase"].upper()} {index+1}/{len(plan)} | {trial["expected"]} | {phase}',hint,
                    f'Countdown {countdown:.1f}s' if phase=='COUNTDOWN' else f'Recording {timer:.1f}/3.0s' if phase=='RECORDING' else 'R/Space starts when ready. S stops early. Q saves and quits.',
                    f'Frames {count} | {presence_text(packed)} | recorded {used+active:.1f}/300s | remaining ~{eta/60:.1f} min incl. 3s review/trial',
                    prediction,notice,'Y/X review | N next | R retry TRAIN/PRACTICE only | U signing uncertain',
                    'Private landmarks only; same-owner unverified development. Model frozen before practice/exam.']
                for j,line in enumerate(lines):app.cv2.putText(preview,line[:148],(12,30+j*33),app.cv2.FONT_HERSHEY_SIMPLEX,.61 if j==0 else .53,(60,230,250) if j==4 else (245,245,245),1)
                app.cv2.imshow(window,preview);key=normalize_key(app.cv2.waitKey(1))
                if key is None:
                    import msvcrt
                    if msvcrt.kbhit():
                        ch=msvcrt.getwch()
                        if ch in ('\x00','\xe0'):
                            if msvcrt.kbhit():msvcrt.getwch()
                        else:key=normalize_key(ord(ch))
                if key==ord('q') or app.cv2.getWindowProperty(window,app.cv2.WND_PROP_VISIBLE)<1:break
                if phase=='READY' and key in (ord('r'),32):phase='COUNTDOWN';phase_start=now;current=None
                elif phase=='RECORDING' and key==ord('s') and frames:finish_capture()
                elif phase=='REVIEW':
                    if key in (ord('y'),ord('x')):
                        if trial['phase']=='train':current['training_confirmed']=key==ord('y');notice='Training execution annotation saved (unverified ASL).'
                        else:
                            if key==ord('y') and not current.get('raw_prediction'):notice='No raw prediction was produced; nothing to confirm. X or N is available.';continue
                            decision=dict(correct=key==ord('y'),time_ns=time.time_ns(),scope='Manual opinion only; automatic/raw scores unchanged')
                            state['manual'][current['record_id']]=decision
                            atomic_json(folder/'records'/f'{current["record_id"]}_manual_{decision["time_ns"]}.json',decision)
                            notice='Manual prediction '+('CONFIRMED' if key==ord('y') else 'INCORRECT')+'; automatic score unchanged.'
                        persist()
                    elif key==ord('u'):current['signing_self_review']='UNSURE';persist();notice='Signing uncertainty saved separately.'
                    elif key==ord('n'):
                        current['advanced']=True;persist();index=next_index(plan,state['records']);current=None;phase='READY';notice='R starts next trial.'
                    elif key==ord('r'):
                        if trial['phase']=='exam':notice='Exam retry disabled; first attempt is retained. Y/X or N.'
                        else:current['retake_requested']=True;current['training_confirmed']=False;persist();current=None;phase='READY'
    finally:
        if frames:finish_capture(False)
        if cap is not None:cap.release()
        if detector is not None:detector.close()
        app.cv2.destroyAllWindows();lock.unlink(missing_ok=True);persist()
        if (folder/'model_freeze.json').exists():assert sha(folder/'model.npz')==json.loads((folder/'model_freeze.json').read_text())['model_sha256']
        print(json.dumps(report(folder,state),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--session',type=Path,required=True);p.add_argument('--resume',action='store_true');p.add_argument('--camera',type=int,default=0);a=p.parse_args()
    if not a.session.resolve().is_relative_to(BASE.resolve()):raise ValueError('Keep recordings inside private_quick_six')
    run(a.session.resolve(),a.resume,a.camera)
