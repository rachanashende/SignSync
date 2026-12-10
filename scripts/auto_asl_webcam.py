"""EXPERIMENTAL automatic isolated-word stream. No R/S controls, media persistence,
trained idle detector, autonomous word/fingerspelling router or ASL translation.

Default is offline smoke test. --live explicitly opens camera. --replay uses
only the existing TRAIN/VAL allowlist and saved raw landmarks; never old TEST.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
import asl_streaming as stream
import validate_geometry_webcam as pipeline
import word_geometry_motion as geometry

ROOT=pipeline.ROOT
DEFAULT_CANDIDATE=ROOT/'results/evaluation/accuracy_sprint/run_20261206_v1/words/fixed_ensemble_probe/candidate_selected.json'


def compile_predictor(model):
    """Use the benchmark's cached graph in the REAL inference path, unchanged weights."""
    row=next(r for r in json.loads((pipeline.w.DATA/'manifest.json').read_text()) if r['split']=='train')
    with np.load(ROOT/row['feature_path'],allow_pickle=False) as f:z={k:f[k] for k in f.files}
    sample=pipeline.w.pack(z,np.ones(454,np.float32),True)[None]
    # Warm/compare using a real TRAIN sequence; its scale is irrelevant to parity,
    # since BOTH paths receive the exact same finite float32 input.
    before=time.perf_counter();reference=model(sample,training=False).numpy();eager_ms=(time.perf_counter()-before)*1000
    @pipeline.w.tf.function(input_signature=[pipeline.w.tf.TensorSpec((None,60,471),pipeline.w.tf.float32)])
    def forward(x):return model(x,training=False)
    before=time.perf_counter();actual=forward(sample).numpy();compile_ms=(time.perf_counter()-before)*1000
    np.testing.assert_allclose(actual,reference,atol=1e-6,rtol=1e-5)
    costs=[]
    for _ in range(10):
        before=time.perf_counter();forward(sample).numpy();costs.append((time.perf_counter()-before)*1000)
    class Predictor:
        def __call__(self,x,training=False):
            if training:raise ValueError('Inference-only compiled runtime')
            return forward(x)
    return Predictor(),dict(parity_passed=True,max_abs_error=float(np.max(np.abs(reference-actual))),
        eager_first_call_ms=eager_ms,compile_and_first_call_ms=compile_ms,
        warm_p50_ms=float(np.median(costs)),warm_p95_ms=float(np.quantile(costs,.95)),
        scope='Real TRAIN numerical warmup only; same inputs/weights, no fitting; not capture or segmentation latency')


def observation(packed,timestamp,ok,width,height):
    raw={key:np.asarray([value]) for key,value in packed.items()}
    raw.update(timestamps_ms=np.asarray([timestamp],np.int64),frame_indices=np.asarray([0],np.int64),inference_ok=np.asarray([ok],np.bool_))
    geo=geometry.convert(raw,width,height)
    return {key:geo[key][0] for key in ('hand_geometry_xyz','hand_body_xy','hand_geometry_valid','hand_body_valid')}


def predict_segment(segment,model,names,scale,width,height,threshold=.6,margin=.15):
    from test_asl_webcam import LandmarkBuffer
    from asl_recording_safety import readiness
    started=time.perf_counter();buffer=LandmarkBuffer(max_frames=240,max_seconds=7)
    for timestamp,(packed,ok) in segment['frames']:buffer.append(timestamp,packed,ok)
    event=dict(stream='word',segment_id=segment['segment_id'],start_ms=segment['start_ms'],end_ms=segment['end_ms'],
        boundary_status=segment['boundary_status'],accepted=False,text='',frames=len(buffer.frames))
    reason=readiness(buffer)
    if reason:return dict(event,status='ABSTAIN_NOT_READY',reason=reason)
    from webcam_framing_gate import segment_coverage
    event['framing_coverage']=segment_coverage(segment)
    batch,geo=pipeline.convert_buffer(buffer,width,height,scale)
    coverage=float(geo['hand_geometry_valid'].any(1).mean());event['hand_coverage']=coverage
    if not geo['hand_geometry_valid'].any():return dict(event,status='ABSTAIN_NO_VALID_GEOMETRY')
    before=time.perf_counter();p=pipeline.w.probabilities(model,batch)[0];end=time.perf_counter()
    order=np.argsort(-p,kind='stable')[:3];confidence=float(p[order[0]]);difference=float(p[order[0]]-p[order[1]])
    accepted=confidence>=threshold and difference>=margin and coverage>=.5 and event['framing_coverage']>=.5 and segment.get('caption_allowed',True)
    return dict(event,accepted=accepted,text=names[int(order[0])] if accepted else '',
        predicted_label=names[int(order[0])],
        status=('CANDIDATE_BOUNDARY_UNVERIFIED' if not segment.get('caption_allowed',True) else ('ABSTAIN_LOW_TRACKING' if coverage<.5 else ('ABSTAIN_FRAMING' if event['framing_coverage']<.5 else ('UNVERIFIED_WORD_CANDIDATE' if accepted else 'ABSTAIN_SCORE')))),
        confidence=confidence,margin=difference,top3=[dict(label=names[int(i)],score=float(p[i])) for i in order],
        model_ms=(end-before)*1000,preprocessing_ms=(before-started)*1000,compute_ms=(end-started)*1000)


def replay(args,model,names,scale):
    rows=json.loads((pipeline.w.DATA/'manifest.json').read_text())
    eligible=[r for r in rows if r['split']==args.replay_split]
    # Cover distinct classes instead of selecting many adjacent AGAIN rows.
    first={}
    for row in eligible:first.setdefault(row['label'],row)
    chosen=list(first.values())[:args.max_clips]
    results=[];all_costs=[]
    for row in chosen:
        path=Path(row['source_npz'])
        if pipeline.w.sha(path)!=row['source_npz_sha256']:raise ValueError('Raw replay source changed')
        with np.load(path,allow_pickle=False) as f:raw={k:f[k] for k in f.files}
        if raw['split'].item()!=args.replay_split:raise ValueError('Replay split mismatch')
        with np.load(ROOT/row['feature_path'],allow_pickle=False) as f:width,height=int(f['width']),int(f['height'])
        engine=stream.Segmenter(stream.SegmentPolicy(emit_tracking_proposals=True));previous=None;previous_time=None;events=[];captions=stream.CaptionStream()
        for i,t in enumerate(raw['timestamps_ms']):
            packed={k:raw[k][i] for k in raw if k.endswith('_landmarks') or k.endswith('_present')}
            ok=bool(raw['inference_ok'][i]);before=time.perf_counter();current=observation(packed,int(t),ok,width,height)
            motion=stream.motion_observation(current,previous,int(t)-previous_time) if previous_time is not None else 0.
            segment=engine.update(int(t),(packed,ok),bool(current['hand_geometry_valid'].any()),motion)
            previous,previous_time=current,int(t)
            all_costs.append((time.perf_counter()-before)*1000)
            if segment:
                event=predict_segment(segment,model,names,scale,width,height,args.threshold,args.margin)
                captions.push(event);events.append(event)
        # No artificial rest frames/flush at clip EOF: incomplete boundaries abstain.
        results.append(dict(source_video_id=row['source_video_id'],split=row['split'],source_label=row['label'],
            events=events,literal_caption=captions.text(),pending_unreleased=bool(engine.active),final_state=engine.state))
    emitted=[e for r in results for e in r['events']]
    accepted=[e for e in emitted if e['accepted']]
    agreements=sum(e.get('text')==r['source_label'] for r in results for e in r['events'] if e['accepted'])
    return dict(scope='SAVED_TRAIN_VAL_CLIP_REPLAY; not genuine continuous accuracy or camera latency',
        source_clips=len(results),results=results,controller_p50_ms=float(np.median(all_costs)) if all_costs else None,
        controller_p95_ms=float(np.quantile(all_costs,.95)) if all_costs else None,
        clips_with_released_segments=sum(bool(r['events']) for r in results),emitted_segments=len(emitted),accepted_segments=len(accepted),
        unreliable_tracking_proposals=sum(e['boundary_status']=='TRACKING_OFFSET_UNVERIFIED' for e in emitted),
        accepted_event_label_agreement=agreements/len(accepted) if accepted else None,
        boundary_limitations='No true boundary annotations, no EOF padding/flush; event label agreement excludes missed clips and is not all-attempt or continuous accuracy',
        test_access=False,camera_opened=False,artificial_frames=0)


def live(args,model,names,scale):
    import test_asl_citizen_webcam as app
    from webcam_framing_gate import FramingGate
    framing=FramingGate();eligible_frames=0;framing_blocks=0
    from guided_asl_check import GuidedCheck
    guided=GuidedCheck() if getattr(args,'guided_check',False) else None
    trial_index=None;pending_trial=None
    ctc_assets=None;mode=args.mode
    if args.experimental_ctc:
        import asl_ctc_runtime
        ctc_assets=asl_ctc_runtime.load(args.ctc_candidate)
    def predict_mode(segment,width,height,selected_mode):
        if selected_mode=='fingerspelling':return asl_ctc_runtime.predict(segment,ctc_assets,width,height)
        return predict_segment(segment,model,names,scale,width,height,args.threshold,args.margin)
    cap=detector=None;future=None;pending=None;engine=stream.Segmenter(stream.SegmentPolicy(emit_tracking_proposals=True));captions=stream.CaptionStream()
    previous=None;previous_time=None;dimensions=None;last='Waiting for genuine motion; boundaries heuristic'
    show=True;clock=app.TimestampClock();origin=time.perf_counter();next_frame=origin
    track=[];loops=[];latencies=[];onset_latencies=[];events=0;rejects=0;inference_errors=0;frames=0
    window='EXPERIMENTAL automatic ASL WORD stream - NOT sentence translation'
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            cap=app.open_camera(args.camera);detector=app.create_detector(ROOT/'models/holistic_landmarker.task')
            app.cv2.namedWindow(window,app.cv2.WINDOW_NORMAL)
            while time.perf_counter()-origin<args.seconds:
                loop_start=time.perf_counter();ok,frame=cap.read()
                if not ok or frame is None:raise RuntimeError('Camera disconnected; partial segment discarded')
                height,width=frame.shape[:2]
                if dimensions is not None and dimensions!=(width,height):raise RuntimeError('Camera dimensions changed; no mixed-format inference')
                dimensions=(width,height)
                if future is not None and future.done():
                    try:
                        event=future.result();event['displayed']=True;events+=1;captions.push(event)
                        if guided:guided.record(pending_trial,event)
                        if event['stream']=='fingerspelling':last=f'CTC UNVERIFIED: {event.get("raw_greedy_text","")} | no sequence confidence'
                        else:last=f'{event["status"]}: {event.get("predicted_label",event.get("text",""))} {event.get("confidence",0):.2f}'
                        latencies.append((time.perf_counter()-pending)*1000)
                        onset_latencies.append((time.perf_counter()-origin)*1000-event['start_ms'])
                        if not event['accepted']:rejects+=1
                    except Exception as error:
                        rejects+=1;last='INFERENCE ERROR: '+str(error)[:90]
                    future=pending=None
                now=time.perf_counter()
                if now>=next_frame:
                    timestamp=clock.next((now-origin)*1000);before=time.perf_counter();display=[]
                    try:packed=app.extract_frame(detector,frame,timestamp,display);inference_ok=True
                    except (ValueError,RuntimeError,app.cv2.error):packed=app.pack_result(None);inference_ok=False;inference_errors+=1
                    track.append((time.perf_counter()-before)*1000);frames+=1
                    current=observation(packed,timestamp,inference_ok,width,height)
                    motion=stream.motion_observation(current,previous,timestamp-previous_time) if previous_time is not None else 0.
                    framed=framing.update(timestamp,packed,inference_ok)
                    eligible=framed and bool(current['hand_geometry_valid'].any())
                    eligible_frames+=int(eligible);framing_blocks+=int(not framed)
                    if guided:
                        index=guided.current(now-origin,framing.armed)
                        if guided.finished(now-origin):break
                        if index != trial_index:
                            engine.discard('GUIDED_PROMPT_CHANGED');previous=None;previous_time=None
                            trial_index=index
                        guided.observe(index,eligible,packed)
                        if index is not None:
                            trial_mode=guided.rows[index]['mode']
                            mode='fingerspelling' if trial_mode=='fingerspelling' and ctc_assets is not None else 'word'
                    if not framing.armed:
                        engine.discard('FRAMING_CHECK');segment=None
                    else:
                        segment=engine.update(timestamp,(packed,inference_ok),eligible,motion)
                    previous,previous_time=current,timestamp;next_frame=now+1/args.fps
                    if segment:
                        if future is None:
                            pending=time.perf_counter();pending_trial=trial_index;future=executor.submit(predict_mode,segment,width,height,mode)
                        else:rejects+=1;last='ABSTAIN_BACKPRESSURE: segment not silently queued'
                preview=frame.copy()
                app.cv2.rectangle(preview,(round(width*.02),round(height*.02)),(round(width*.98),round(height*.98)),(70,220,70) if framing.armed and not framing.message else (0,180,255),2)
                if show and 'packed' in locals():app.draw_skeleton(preview,packed,getattr(display[0],'pose_landmarks',None) if display else None)
                if args.mirror_preview:preview=app.cv2.flip(preview,1)
                preview=app.cv2.resize(preview,(960,round(height*960/width)));preview=app.cv2.copyMakeBorder(preview,260 if guided else 230,0,0,0,app.cv2.BORDER_CONSTANT)
                lines=['EXPERIMENTAL automatic stream | Q quit | C clear | L skeleton | W word | F experimental CTC',
                    f'{mode} | {engine.state}; frames {len(engine.active)}; MediaPipe errors {inference_errors}; no trained idle class',
                    last,'LITERAL TOKENS (not contextual ASL-English translation):',captions.text(),
                    framing.message or 'FRAMING OK: one-handed signs allowed; keep hands and shoulders inside guide',
                    'Sign, then briefly hold still with hands visible. No media saved; no sentence translation.']
                if guided:
                    remaining=64-(time.perf_counter()-origin-guided.started) if guided.started is not None else 90-(time.perf_counter()-origin)
                    lines.append(guided.instruction(trial_index)+f' | {max(0,remaining):.0f}s left')
                for i,line in enumerate(lines):app.cv2.putText(preview,line[:115],(10,26+i*30),app.cv2.FONT_HERSHEY_SIMPLEX,.52,(245,245,245),1)
                app.cv2.imshow(window,preview);key=app.cv2.waitKey(1)&255
                if 65<=key<=90:key+=32
                loops.append((time.perf_counter()-loop_start)*1000)
                if key==ord('q') or app.cv2.getWindowProperty(window,app.cv2.WND_PROP_VISIBLE)<1:break
                if key==ord('c'):captions.clear()
                if key==ord('l'):show=not show
                if key==ord('w') and not guided:mode='word';engine.discard('MODE_CHANGED')
                if key==ord('f') and not guided:
                    if ctc_assets is not None:mode='fingerspelling';engine.discard('MODE_CHANGED')
                    else:last='CTC disabled: recognition gate failed; use explicit --experimental-ctc for debugging'
            if future is not None:
                try:
                    event=future.result();event['displayed']=False;events+=1;captions.push(event)
                    if guided:guided.record(pending_trial,event)
                    if not event['accepted']:rejects+=1
                except Exception as error:
                    rejects+=1;last='INFERENCE ERROR: '+str(error)[:90]
        finally:
            if cap is not None:cap.release()
            if detector is not None:detector.close()
            app.cv2.destroyAllWindows()
    def timing(values):return dict(count=len(values),p50_ms=float(np.median(values)) if values else None,p95_ms=float(np.quantile(values,.95)) if values else None)
    # Timing only: no personal recognized words or camera media persisted.
    return dict(scope='ACTUAL_CAMERA_ENGINEERING_SMOKE_NOT_RECOGNITION_ACCURACY',camera_opened=cap is not None,
        frames=frames,events=events,rejects=rejects,inference_errors=inference_errors,
        framing_preflight_passed=framing.armed,eligible_frames=eligible_frames,framing_blocked_frames=framing_blocks,
        source_dimensions=list(dimensions) if dimensions else None,sampling_max_hz=args.fps,
        tracking=timing(track),loop=timing(loops),segment_release_to_preview=timing(latencies),
        heuristic_segment_start_to_preview=timing(onset_latencies),
        latency_scope='Result available to preview loop; not hardware display timing or expert-verified sign-end latency. Undisplayed shutdown results excluded.',
        boundary_delay_ms=engine.policy.release_ms,media_saved=False,caption_tokens_saved=False,
        final_mode=mode,ctc_enabled=ctc_assets is not None,automatic_mode_routing=False,
        guided_check=guided.summary() if guided else None,
        limitation='Heuristic motion/score abstention is not trained idle rejection; uninterrupted signing and ASL translation unsupported')


def main():
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group()
    mode.add_argument('--live',action='store_true');mode.add_argument('--replay',action='store_true')
    p.add_argument('--candidate',type=Path,default=DEFAULT_CANDIDATE);p.add_argument('--output',type=Path)
    p.add_argument('--mode',choices=['word','fingerspelling'],default='word');p.add_argument('--experimental-ctc',action='store_true')
    p.add_argument('--guided-check',action='store_true',help='One <=90s prompted, self-reported check; no media/landmarks saved')
    p.add_argument('--freeze',type=Path,help='Pre-camera candidate/code hash manifest; required for guided check')
    p.add_argument('--ctc-candidate',type=Path,default=ROOT/'results/evaluation/accuracy_sprint/run_20261206_v1/ctc_fast/runtime_candidate.json')
    p.add_argument('--camera',type=int,default=0);p.add_argument('--seconds',type=float,default=300)
    p.add_argument('--fps',type=float,default=15);p.add_argument('--threshold',type=float,default=.6);p.add_argument('--margin',type=float,default=.15)
    p.add_argument('--mirror-preview',action='store_true');p.add_argument('--replay-split',choices=['train','val'],default='train');p.add_argument('--max-clips',type=int,default=6)
    args=p.parse_args()
    if args.guided_check:
        if not args.live or not args.experimental_ctc or args.output is None or args.freeze is None:
            raise ValueError('Guided check requires --live --experimental-ctc --freeze MANIFEST.json --output NEW.json')
        args.seconds=min(args.seconds,90)
    if not 0<args.seconds<=1800 or not 1<=args.fps<=30 or not 0<=args.threshold<=1 or not 0<=args.margin<=1 or not 1<=args.max_clips<=50:raise ValueError('Invalid bounded runtime or score settings')
    if args.mode=='fingerspelling' and (not args.experimental_ctc or not args.live):raise ValueError('Fingerspelling requires --live --experimental-ctc; it is unverified and never auto-accepted')
    if args.output and args.output.exists():raise FileExistsError('Existing report preserved')
    if args.freeze:
        from freeze_live_sprint import verify
        verify(args.freeze,args.candidate,args.ctc_candidate)
    model,names,scale,config=pipeline.load_candidate(args.candidate)
    model,compiled=compile_predictor(model)
    if args.live:result=live(args,model,names,scale)
    elif args.replay:result=replay(args,model,names,scale)
    else:
        row=next(r for r in json.loads((pipeline.w.DATA/'manifest.json').read_text()) if r['split']=='train')
        with np.load(ROOT/row['feature_path'],allow_pickle=False) as f:z={key:f[key] for key in f.files}
        p0=pipeline.w.probabilities(model,pipeline.w.pack(z,scale,True)[None]);result=dict(scope='OFFLINE_TRAIN_SMOKE',shape=list(p0.shape),finite=bool(np.isfinite(p0).all()),sum=float(p0.sum()),camera_opened=False)
    result['stream_contract']=stream.VERSION;result['candidate_sha256']=pipeline.w.sha(args.candidate);result['compiled_runtime']=compiled
    if args.freeze:result['pre_camera_freeze_sha256']=pipeline.w.sha(args.freeze)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
