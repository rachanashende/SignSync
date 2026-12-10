"""Twelve failing-class TRAIN clips -> narrow frozen-head fit -> FREE, same camera.

No exams. R/Space starts timed TRAIN; Y confirms actual prompt; X excludes;
N next, R in review retry. FREE: C clear/save attempt, Y/X opinions, Q quit.
Only TRAIN landmarks are saved; fresh FREE data never enters fitting.
"""
import argparse,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from focused_repair_core import TARGETS,plan,fit_session,route_with_support
from quick_six_core import descriptor
from quick_six_webcam import make_payload,presence_text
from word40_eval_core import atomic_json,sha

ROOT=Path(__file__).resolve().parents[1]
SIX=ROOT/'results/evaluation/unified_six_sentence/run_20261209_v1/six_mlp'
FIVE=ROOT/'results/evaluation/five_letters/run_20261209_s2/shape_mlp/candidate.json'
NUMBER=ROOT/'dataset/phase3/private_clause_v2/owner_20261210_v1/number_model'
HINTS={
 'TODAY':'Your practiced TODAY sign: both hands visible. Perform once, then hold/relax.',
 'ME':'Point toward your own chest with index finger. Keep the hand and shoulders visible.',
 'THIRTY':'Complete 3-to-0 movement, palm forward; do NOT hold static THREE or rotate a fist.',
 'MORNING':'Use your practiced two-handed MORNING movement; keep both hands in frame.',
 'B':'Four fingers straight together; thumb across palm. Hold near camera centre.',
 'M':'Thumb under index/middle/ring fingers; hold the M handshape, not S or T.'}


def run(folder,resume=False,camera=0,free_only=False,profile=None):
    selected_plan=profile.plan() if profile else plan()
    hints=profile.HINTS if profile else HINTS
    if folder.exists():
        if not resume:raise FileExistsError('Existing focused session preserved; use --resume')
        state=json.loads((folder/'session.json').read_text())
        if state['plan']!=selected_plan:raise ValueError('Protocol changed')
    else:
        folder.mkdir(parents=True);(folder/'.gitignore').write_text('*\n');(folder/'records').mkdir()
        state=dict(version='MOTION_CONTRAST_v1' if profile else 'FOCUSED_OUTPUT_HEAD_REPAIR_v4',plan=selected_plan,records=[],advanced=[],trained=False,
            privacy='Local TRAIN/EVAL raw hand/body-eight landmarks; FREE metrics/opinions only; no video/images/facial coordinates or transfer' if profile else 'TRAIN raw8 landmarks only; FREE metrics/opinions only; no video/images/facial coordinates or transfer',
            verified_asl=False,training_scope='Confirmed failing-class TRAIN clips, never free evaluation')
        atomic_json(folder/'session.json',state)
    for r in state['records']:
        if sha(folder/r['path'])!=r['sha256']:raise ValueError('Saved TRAIN source changed')
    pending=[t for t in state['plan'] if t['trial_id'] not in state['advanced']];i=0
    phase='FREE' if free_only or not pending else 'READY';frames=[];packed=None;current=None;engine=None;fit_error=None;dimensions=None
    for r in reversed(state['records']):
        if pending and r['trial_id']==pending[0]['trial_id'] and phase!='FREE':current=r;phase='REVIEW';break
    origin=time.perf_counter();phase_start=origin;last=-1;notice='R starts one shown sign. TRAIN: Y confirms actual execution; N next.'
    cap=detector=None;lock=folder/'ACTIVE.lock';last_status=-1
    with lock.open('x') as f:f.write('Focused TRAIN/free camera active')
    import test_asl_citizen_webcam as app
    from clause_stream_engine import ClauseEngine
    from diagnose_asl_webcam import normalize_key
    class FocusedEngine(ClauseEngine):
        def infer(self,segment,width,height):
            e=super().infer(segment,width,height);e['routed']=route_with_support(e['word'],e['six'],self.number_classes or [])
            return e
    def persist():
        atomic_json(folder/'session.json',state)
        if profile:atomic_json(folder/'evaluation_summary.json',profile.summary(state['records']))
    def prepare_engine():return profile.make_engine(SIX,FIVE,NUMBER) if profile else FocusedEngine(SIX,FIVE,number_model=NUMBER)
    def fit_and_switch():
        nonlocal engine,notice,fit_error
        model=folder/'model'
        if profile:
            if not (model/'candidate.json').exists():profile.fit_session(folder,model)
            profile.install(engine,model);state['trained']=True
            state['active_component_sha256']=engine.contrast_config['model_sha256'];persist()
            notice='Frozen contrast candidate active. Fresh tests never enter training. C clears FREE; Q quits.'
            engine.reset();return
        if not (model/'candidate.json').exists():
            try:fit_session(folder,model);state['trained']=True;persist()
            except Exception as error:fit_error=f'{type(error).__name__}: {error}';state['fit_error']=fit_error;persist()
        if (model/'candidate.json').exists():
            c=json.loads((model/'candidate.json').read_text())
            if sha(model/'model.npz')!=c['model_sha256']:raise ValueError('New frozen head changed')
            with np.load(model/'model.npz',allow_pickle=False) as f:engine.number_model={k:f[k] for k in f.files}
            engine.number_classes=c['classes'];state['active_component_sha256']=c['model_sha256']
            state['trained']=True
            if state.get('fit_error'):state['prior_fit_error']=state['fit_error'];state['fit_error']=None
            if (model/'letters/candidate.json').exists():
                from owner_five_letters import load
                engine.five,engine.five_config=load(model/'letters/candidate.json',True)
            notice='FREE LIVE: latest available frozen heads. C clear/save, Y/X opinion, Q quit. No exams or expected live sentence.'
        else:notice='FREE using preserved models; focused fit unavailable. '+str(fit_error)
        engine.reset();persist()
    def save_trial(complete=True):
        nonlocal frames,current,phase
        t=pending[i];rid=t['trial_id']+'_'+str(time.time_ns());p=folder/'records'/(rid+'.npz')
        small=make_payload(frames,*dimensions)
        with p.open('xb') as f:np.savez_compressed(f,**small)
        current=dict(trial_id=t['trial_id'],phase=t.get('phase','train'),label=t['label'],path=str(p.relative_to(folder)),sha256=sha(p),confirmed=False,complete=complete,
            frames=len(frames),usable=False,recorded_seconds=(frames[-1][0]-frames[0][0])/1000 if len(frames)>1 else 0.)
        try:
            value,q=descriptor(small);cache=folder/'records'/(rid+'_descriptor.npy')
            with cache.open('xb') as f:np.save(f,value,allow_pickle=False)
            usable=complete and (q['either_hand_rate']>=.5 or t['label']=='IDLE')
            if t['label'] in ('B','M'):
                h=small['right_hand_landmarks'];in_bounds=np.all((h[:,:,:2]>=.02)&(h[:,:,:2]<=.98),axis=(1,2))&small['right_hand_present']
                usable=usable and float(in_bounds.mean())>=.5
            current.update(q,usable=bool(usable),descriptor_path=str(cache.relative_to(folder)))
        except ValueError as error:current['error']=str(error)
        if profile and t.get('phase')!='train' and engine is not None:
            try:current['evaluation']=profile.evaluate(engine,small,t)
            except Exception as error:current['evaluation']=dict(error=str(error),used_for_training=False)
        state['records'].append(current);frames=[];phase='REVIEW';persist()
    def save_free(reason):
        if engine is None:return
        result=engine.finish(clock.next((time.perf_counter()-origin)*1000));atomic_json(folder/'records'/f'fresh_free_{time.time_ns()}.json',dict(reason=reason,prediction=result,
            ground_truth=None,verified_accuracy=None,used_for_training=False,active_component_sha256=state.get('active_component_sha256')))
    window='FOCUSED REPAIR then FREE | R record | Y/X review | N next | C clear FREE | Q quit'
    clock=app.TimestampClock()
    with ThreadPoolExecutor(max_workers=1) as warm:
        ready=warm.submit(prepare_engine)
        try:
            cap=app.open_camera(camera);detector=app.create_detector(ROOT/'models/holistic_landmarker.task')
            app.cv2.namedWindow(window,app.cv2.WINDOW_NORMAL);app.cv2.resizeWindow(window,1280,900)
            print('MOTION CONTRAST CAMERA OPEN: 20 TRAIN holds/movements, bounded fit, 10 fresh tests + 4 sequences, then automatic FREE.' if profile else 'FOCUSED LIVE CAMERA OPEN: 12 short TRAIN clips, one narrow fit, automatic FREE with NO exams or camera restart.',flush=True)
            while time.perf_counter()-origin<3600:
                ok,frame=cap.read();now=time.perf_counter()
                if not ok or frame is None:raise RuntimeError('Camera disconnected; all saved data retained')
                h,w=frame.shape[:2]
                if dimensions is not None and dimensions!=(w,h):raise RuntimeError('Camera dimensions changed')
                dimensions=(w,h);trial=pending[i] if i<len(pending) else None
                needs_model=phase=='FREE' or (profile and trial and trial.get('phase')!='train')
                if needs_model and engine is None:
                    if ready.done():engine=ready.result();fit_and_switch()
                    else:notice='Cached models warming once; preview stays active. No per-trial GRU training.'
                if now-last>=1/15:
                    ts=clock.next((now-origin)*1000);last=now
                    try:packed=app.extract_frame(detector,frame,ts);landmarks_ok=True
                    except (ValueError,RuntimeError,app.cv2.error):packed=app.pack_result(None);landmarks_ok=False
                    if phase=='RECORDING':frames.append((ts,packed,landmarks_ok))
                    if engine is not None and (phase=='FREE' or (profile and phase=='RECORDING' and trial.get('phase')=='sequence_eval')):engine.observe(packed,ts,landmarks_ok,w,h)
                if phase=='COUNTDOWN' and now-phase_start>=3:phase='RECORDING';phase_start=now;frames=[]
                if phase=='RECORDING' and now-phase_start>=trial.get('seconds',2.5):save_trial()
                snapshot=engine.caption.snapshot() if engine is not None and phase=='FREE' else None
                tokens=' '.join(f'{e["token"]}({e["confidence"]:.0%})' for e in snapshot['tokens']) if snapshot else ''
                raw='Raw predictions begin after TRAIN; labels are human-confirmed, not inferred.'
                if engine and phase=='FREE':
                    e=next((e for e in reversed(engine.events) if e['kind']=='segment'),None)
                    if e:raw=f'WORD {e["word"].get("predicted_label","?")} {e["word"].get("confidence",0):.0%} | PERSONAL {e["six"].get("predicted_label","?")} {e["six"].get("confidence",0):.0%} | {e["routed"]["status"]}'
                    if e and e.get('contrast'):
                        c=e['contrast'];raw=f'RAW OVERLAY {c["predicted_label"]} {c["confidence"]:.0%} | motion valid {c.get("motion_gate_passed")} | {e["routed"]["status"]}'
                    if engine.latest_letter:raw+=f' | LETTER {engine.latest_letter["label"]} {engine.latest_letter["confidence"]:.0%}'
                    if getattr(engine,'input_idle',False):raw='IDLE/NO HANDS | all recognition outputs suppressed; completed captions preserved'
                    if now-last_status>=2:
                        atomic_json(folder/'live_status.json',dict(idle_no_hands=getattr(engine,'input_idle',False),observations=getattr(engine,'observations',0),
                            idle_observations=getattr(engine,'idle_observations',0),stale_results_discarded=getattr(engine,'stale_discarded',0),
                            latest_letter=engine.latest_letter,caption=snapshot,latest_compute_ms=e.get('compute_ms') if e else None,
                            active_component_sha256=state.get('active_component_sha256'),ground_truth=None,used_for_training=False))
                        last_status=now
                preview=frame.copy()
                if packed is not None:app.draw_skeleton(preview,packed)
                preview=app.cv2.flip(preview,1);preview=app.cv2.resize(preview,(1280,round(h*1280/w)));preview=app.cv2.copyMakeBorder(preview,300,0,0,0,app.cv2.BORDER_CONSTANT)
                title='FREE LIVE - individual words, letters, clauses; no expected sentence' if phase=='FREE' else f'{trial.get("phase","train").upper()} {i+1}/{len(pending)} | {trial.get("prompt",trial["label"])} | {phase}'
                timer=f'Countdown {max(0,3-(now-phase_start)):.1f}s' if phase=='COUNTDOWN' else f'Recording {now-phase_start:.1f}/{trial.get("seconds",2.5)}s' if phase=='RECORDING' else 'R start | Y/X confirm/unsure | N next'
                if current and current.get('evaluation'):
                    ev=current['evaluation'];raw='ACTUAL TEST: '+str(ev.get('predicted_label',ev.get('actual',{}).get('caption',ev.get('error','?'))))+' '+str(round(ev.get('confidence',0)*100,1))+'% | automatic accepted '+str(ev.get('accepted'))
                lines=[title,hints.get(trial['label'],'Sign the shown sequence naturally, then relax. No expected tokens enter prediction.') if phase!='FREE' and trial else 'C saves/clears an attempt. Sign freely; no manual recognition-mode switching.',
                    f'{timer} | frames {len(frames)} | {presence_text(packed)}',raw,'TOKENS: '+(tokens[-145:] or '(none)'),
                    'ACTUAL CAPTION: '+((snapshot or {}).get('caption') or '(insufficient recognized components)'),notice,
                    'TRAIN only failing classes. FREE results are separate and never used for fitting. Confidence is uncalibrated.']
                for j,line in enumerate(lines):app.cv2.putText(preview,line[:155],(10,29+j*34),app.cv2.FONT_HERSHEY_SIMPLEX,.55,(70,230,250) if j in (4,5) else (245,245,245),1)
                app.cv2.imshow(window,preview);key=normalize_key(app.cv2.waitKey(1))
                if key is None:
                    import msvcrt
                    if msvcrt.kbhit():
                        ch=msvcrt.getwch()
                        if ch in ('\x00','\xe0'):
                            if msvcrt.kbhit():msvcrt.getwch()
                        else:key=normalize_key(ord(ch))
                if key==ord('q') or app.cv2.getWindowProperty(window,app.cv2.WND_PROP_VISIBLE)<1:break
                if phase=='READY' and key in (32,ord('r')):
                    if needs_model and engine is None:notice='Models warming; wait for ready before R.'
                    else:
                        phase='COUNTDOWN';phase_start=now;current=None
                        if engine is not None:engine.reset()
                elif phase=='RECORDING' and key==ord('s') and frames:save_trial()
                elif phase=='REVIEW':
                    if key in (ord('y'),ord('x')):
                        if current['phase']=='train':
                            current['confirmed']=key==ord('y') and current['usable'];notice='TRAIN confirmation saved.' if current['confirmed'] else 'Excluded from TRAIN. R retries if tracking/execution was uncertain.'
                        else:current['manual_correct']=key==ord('y');notice='Manual opinion saved separately; automatic test prediction unchanged.'
                        persist()
                    elif key==ord('r'):phase='READY';current=None
                    elif key==ord('n'):
                        if profile and trial.get('phase')=='train' and not current.get('confirmed'):
                            notice='TRAIN clip not confirmed/usable: R retakes only this trial; Y confirms if correctly performed. Q safely saves and exits.'
                        else:
                            state['advanced'].append(trial['trial_id']);persist();i+=1;current=None;phase='READY' if i<len(pending) else 'FREE'
                elif phase=='FREE' and engine is not None:
                    if key==ord('c'):save_free('clear');engine.reset()
                    elif key in (ord('y'),ord('x')):atomic_json(folder/'records'/f'fresh_opinion_{time.time_ns()}.json',dict(correct=key==ord('y'),prediction=engine.caption.snapshot(),reference=None,used_for_training=False))
                if key==ord('f') and phase!='RECORDING' and (not profile or state['trained']):phase='FREE'
        finally:
            if frames:save_trial(False)
            if engine is not None:save_free('quit');engine.close()
            elif ready.done():ready.result().close()
            if cap is not None:cap.release()
            if detector is not None:detector.close()
            app.cv2.destroyAllWindows();lock.unlink(missing_ok=True);persist()
            print(json.dumps(dict(session=str(folder),trained=state['trained'],fit_error=fit_error,free_test_accuracy=None),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--session',type=Path,required=True);p.add_argument('--resume',action='store_true');p.add_argument('--free-only',action='store_true');p.add_argument('--camera',type=int,default=0);a=p.parse_args()
    if not a.session.resolve().is_relative_to((ROOT/'dataset/phase3/private_personal_sequence').resolve()):raise ValueError('Private session folder required')
    run(a.session.resolve(),a.resume,a.camera,a.free_only)
