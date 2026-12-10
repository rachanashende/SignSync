"""Private TRAIN-only letter/number/motion contrast; frozen models stay unchanged."""
import json, random, time
from pathlib import Path
import numpy as np
from quick_six_core import descriptor, HINTS as SIGN_HINTS
from word40_eval_core import atomic_json, sha
from collect_geometry_trials import inflate
from word_geometry_motion import convert
from owner_five_letters import hand_shape_features

ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT/'dataset/phase3/private_personal_sequence/focused_20261210_v1/model'
CLASSES=['B','M','S','I','T','THREE','THIRTY','AT_LOCATION','OTHER','IDLE']
HINTS=dict(SIGN_HINTS, B='Hold B clearly; four fingers together, thumb across palm. Keep the entire hand visible.',
 M='Hold your practiced M, thumb under three fingers; do not rotate the fist.',
 S='Hold S: closed fist, thumb across the FRONT of curled fingers. Keep it static; do not make 30.',
 I='Hold I: little finger extended, other fingers curled.',
 T='Hold T: thumb between index and middle fingers; keep the fist static.',
 THREE='THREE: thumb, index and middle extended. Hold it; do not close to zero.',
 THIRTY='THIRTY: perform the COMPLETE practiced 3-to-0 movement. Then relax; do not just hold THREE.',
 AT_LOCATION='PERSONALIZED, unverified ASL: perform your trained closed-fist circular ROTATION; a static fist is NOT this class.',
 OTHER='Non-target transitions: slowly change relaxed handshapes or adjust sleeve. Do not hold a target letter.')

def plan():
    rng=random.Random(107);result=[]
    for repeat in range(2):
        labels=CLASSES.copy();rng.shuffle(labels)
        for label in labels:result.append(dict(trial_id=f'c{len(result)+1:02}',label=label,seconds=2.5,phase='train'))
    labels=CLASSES.copy();rng.shuffle(labels)
    for label in labels:result.append(dict(trial_id=f'c{len(result)+1:02}',label=label,seconds=2.5,phase='eval'))
    for text in ['BMSIT','AT BMSIT','8:30 AM','TODAY ME AT COLLEGE BMSIT / ARRIVE EIGHT THIRTY MORNING']:
        result.append(dict(trial_id=f'c{len(result)+1:02}',label='SEQUENCE',prompt=text,seconds=12. if '/' not in text else 25.,phase='sequence_eval'))
    return result

def features(small):
    """Existing1375 + right-hand mean/std shape288 + native-time motion8.

    Motion uses adjacent valid frames only, never bridges >250ms tracking gaps.
    Shape retains hand orientation as well as distances and bends; no mirroring.
    """
    value,quality=descriptor(small);raw=inflate(small)
    z=convert(raw,int(small['width']),int(small['height']))
    valid=z['hand_geometry_valid'][:,1];g=z['hand_geometry_xyz'][:,1]
    shape=hand_shape_features(g[valid]) if valid.any() else np.zeros((1,288),np.float32)
    t=z['timestamps_ms'];dt=np.diff(t)/1000
    adjacent=valid[1:]&valid[:-1]&(dt>0)&(dt<=.25)
    speeds=np.linalg.norm(np.diff(g,axis=0),axis=2).mean(1)/dt
    # MCP orientation changes detect rotation even if the wrist stays stationary.
    u=g[:,9,:];u=u/np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-6)
    orientation=np.linalg.norm(np.diff(u,axis=0),axis=1)/dt
    body=z['hand_body_xy'][:,1,0];bvalid=z['hand_body_valid'][:,1]
    badj=bvalid[1:]&bvalid[:-1]&(dt>0)&(dt<=.25)
    wrist=np.linalg.norm(np.diff(body,axis=0),axis=1)/dt
    def stats(v,mask):
        a=v[mask];return [float(np.median(a)),float(np.quantile(a,.9))] if len(a) else [0.,0.]
    motion=np.asarray(stats(speeds,adjacent)+stats(orientation,adjacent)+stats(wrist,badj)+[float(adjacent.mean()),float(badj.mean())],np.float32)
    x=np.concatenate([value,shape.mean(0),shape.std(0),motion]).astype(np.float32)
    if x.shape!=(1959,) or not np.isfinite(x).all():raise ValueError('Invalid motion contrast features')
    return x,quality,motion

def probabilities(x,q):
    a=np.clip((np.atleast_2d(x)-q['mean'])/q['std'],-5,5)
    v=np.maximum(a@q['w1']+q['b1'],0)@q['w2']+q['b2'];v-=v.max(1,keepdims=True)
    p=np.exp(v);return p/p.sum(1,keepdims=True)

def predict(small,q,config):
    x,quality,motion=features(small);p=probabilities(x,q)[0];order=np.argsort(-p);i=int(order[0]);label=CLASSES[i]
    accepted=bool(p[i]>=.8 and p[i]-p[order[1]]>=.25 and (quality['either_hand_rate']>=.5 or label=='IDLE'))
    gate=True
    if label in ('THIRTY','AT_LOCATION'):
        floor=config['motion_floors'][label]
        gate=bool(motion[1]>=floor[0] or motion[3]>=floor[1] or motion[5]>=floor[2])
        accepted=accepted and gate
    return dict(predicted_label=label,confidence=float(p[i]),margin=float(p[i]-p[order[1]]),accepted=accepted,
        probabilities=p.tolist(),motion=motion.tolist(),motion_gate_passed=gate,quality=quality)

def route(base,contrast):
    if contrast['accepted']:
        label=contrast['predicted_label']
        if label in ('OTHER','IDLE') and base.get('accepted') and base.get('token') not in ('THREE','THIRTY','AT_LOCATION'):
            return base
        if label in CLASSES[:5]+['OTHER','IDLE']:
            return dict(accepted=False,status='LETTER_OR_NEGATIVE_CONTRAST',contrast_label=label)
        if base.get('accepted') and base.get('token')!=label:
            return dict(accepted=False,status='CONTRAST_COMPONENT_CONFLICT')
        return dict(accepted=True,token=label,source='motion_contrast',confidence=contrast['confidence'],status='PERSONAL_MOTION_CONTRAST')
    if base.get('token') in ('THIRTY','AT_LOCATION','THREE'):
        return dict(accepted=False,status='CONTRAST_REQUIRED_FOR_COMPETING_COMPONENT')
    return base

def fit_session(session,output):
    if output.exists():raise FileExistsError('Prior contrast model preserved')
    final_output=output
    output=output.with_name(output.name+'_training_'+str(time.time_ns()))
    state=json.loads((session/'session.json').read_text())
    rows=[r for r in state['records'] if r.get('phase')=='train' and r.get('confirmed') and r.get('usable')]
    if any(sum(r['label']==c for r in rows)<2 for c in CLASSES):raise ValueError('Two confirmed TRAIN clips per contrast class required; R retries unsure clips.')
    x=[];y=[];motions={c:[] for c in CLASSES};pins={};letter_rows=[]
    def add(path,label):
        with np.load(path,allow_pickle=False) as f:small={k:f[k] for k in f.files}
        value,quality,motion=features(small);x.append(value);y.append(CLASSES.index(label));motions[label].append(motion)
        pins[str(path.resolve())]=sha(path)
        return small
    for r in rows:
        path=session/r['path']
        if sha(path)!=r['sha256']:raise ValueError('TRAIN source changed')
        small=add(path,r['label']);letter_rows.append((small,r['label']))
    new_motion_floors={c:np.maximum(np.min(np.asarray(motions[c])[:,[1,3,5]],axis=0)*.5,1e-4).tolist() for c in ('THIRTY','AT_LOCATION')}
    # Reuse confirmed TRAIN only; never use old practice, live feedback or exams.
    prior=ROOT/'dataset/phase3/private_personal_sequence/focused_20261210_v1'
    for r in json.loads((prior/'session.json').read_text())['records']:
        if r.get('phase')=='train' and r.get('confirmed') and r.get('usable') and r['label'] in CLASSES:
            path=prior/r['path']
            if sha(path)!=r['sha256']:raise ValueError('Prior TRAIN source changed')
            add(path,r['label'])
    a=np.asarray(x,np.float32);y=np.asarray(y);mean=a.mean(0);std=np.maximum(a.std(0),.05);a=np.clip((a-mean)/std,-5,5)
    rng=np.random.default_rng(107);q=dict(mean=mean,std=std,w1=(rng.normal(size=(1959,32))*np.sqrt(2/1959)).astype(np.float32),
        b1=np.zeros(32,np.float32),w2=(rng.normal(size=(32,10))*.1).astype(np.float32),b2=np.zeros(10,np.float32))
    keys=('w1','b1','w2','b2');m={k:np.zeros_like(q[k]) for k in keys};v={k:np.zeros_like(q[k]) for k in keys};history=[];start=time.perf_counter()
    for epoch in range(1,301):
        z=a@q['w1']+q['b1'];h=np.maximum(z,0);logits=h@q['w2']+q['b2'];logits-=logits.max(1,keepdims=True);p=np.exp(logits);p/=p.sum(1,keepdims=True)
        loss=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-8)).mean());history.append(dict(epoch=epoch,train_loss=loss,train_accuracy=float((p.argmax(1)==y).mean())))
        if (epoch>=40 and loss<.02) or time.perf_counter()-start>8:break
        d=p.copy();d[np.arange(len(y)),y]-=1;d/=len(y);dh=(d@q['w2'].T)*(z>0)
        gradients=dict(w2=h.T@d+1e-4*q['w2'],b2=d.sum(0),w1=a.T@dh+1e-4*q['w1'],b1=dh.sum(0))
        for k in keys:
            m[k]=.9*m[k]+.1*gradients[k];v[k]=.999*v[k]+.001*gradients[k]**2
            q[k]-=.003*(m[k]/(1-.9**epoch))/(np.sqrt(v[k]/(1-.999**epoch))+1e-8)
    floors=new_motion_floors
    output.mkdir();(output/'.gitignore').write_text('*\n')
    with (output/'contrast.npz').open('xb') as f:np.savez_compressed(f,**q)
    config=dict(classes=CLASSES,version='PERSONAL_MOTION_CONTRAST1959_v1',model_sha256=sha(output/'contrast.npz'),motion_floors=floors,
        threshold=.8,margin=.25,source_pins=pins,eval_used_for_training=False,verified_asl=False,independent_signer=False,
        AT_LOCATION='Personal circular fist rotation, unverified ASL; static fist is a competing negative',base_component_sha256=sha(PREVIOUS/'model.npz'))
    atomic_json(output/'candidate.json',config);atomic_json(output/'history.json',history)
    # Letter-head refresh uses only middle frames of genuine static TRAIN holds.
    from owner_five_letters import load
    from five_letter_core import CLASSES as LETTER_CLASSES
    from focused_repair_core import head_fit
    original,_=load(PREVIOUS/'letters/candidate.json',True);lx=[];ly=[]
    for small,label in letter_rows:
        if label not in CLASSES[:6]+['OTHER']:continue
        z=convert(inflate(small),int(small['width']),int(small['height']));t=z['timestamps_ms']
        keep=z['hand_geometry_valid'][:,original.side]&(t>=t[0]+350)&(t<=t[-1]-200)
        g=z['hand_geometry_xyz'][keep,original.side].reshape(-1,63)
        lx.extend(g);ly.extend([LETTER_CLASSES.index(label) if label in CLASSES[:5] else 1]*len(g))
    if any(ly.count(LETTER_CLASSES.index(c))<8 for c in CLASSES[:5]):raise ValueError('Insufficient tracked static TRAIN letter frames')
    repaired,lh=head_fit(lx,ly,original.parameters,list(LETTER_CLASSES),list(LETTER_CLASSES[1:]),shape=True)
    letters=output/'letters';letters.mkdir()
    with (letters/'hand_mlp.npz').open('xb') as f:np.savez_compressed(f,**repaired,side=np.asarray(original.side))
    atomic_json(letters/'candidate.json',dict(schema='OWNER_FIVE_LETTERS_MLP_v1',model=str((final_output/'letters/hand_mlp.npz').resolve()),sha256=sha(letters/'hand_mlp.npz'),
        classes=list(LETTER_CLASSES),hand_side=original.side,release_eligible=False))
    atomic_json(letters/'history.json',lh)
    assert all(sha(Path(p))==digest for p,digest in pins.items())
    output.rename(final_output)
    print('CONTRAST TRAINED; fresh scored tests follow. TRAIN accuracy is NOT webcam accuracy.',history[-1],flush=True)

def install(engine,output):
    from owner_five_letters import load
    c=json.loads((output/'candidate.json').read_text())
    if sha(output/'contrast.npz')!=c['model_sha256']:raise ValueError('Contrast model changed')
    with np.load(output/'contrast.npz',allow_pickle=False) as f:engine.contrast={k:f[k] for k in f.files}
    engine.contrast_config=c;engine.five,engine.five_config=load(output/'letters/candidate.json',True)

def make_engine(six,five,number,caption_factory=None):
    from clause_stream_engine import ClauseEngine
    from focused_repair_core import route_with_support
    from quick_six_webcam import make_payload
    from owner_five_letters import load
    class ContrastEngine(ClauseEngine):
        def reset(self):
            super().reset()
            if caption_factory:self.caption=caption_factory()
        def infer(self,segment,width,height):
            e=super().infer(segment,width,height);base=route_with_support(e['word'],e['six'],self.number_classes)
            c=predict(make_payload([(t,p,ok) for t,(p,ok) in segment['frames']],width,height),self.contrast,self.contrast_config)
            e['contrast']=c;e['routed']=route(base,c);return e
        def observe(self,packed,timestamp,ok,width,height):
            # A held letter refreshes activity, not output: no duplicate on a hold.
            # Closing the name remains release-based and has no expected-name input.
            if self.burst and self.latest_letter and self.latest_letter['valid'] and self.latest_letter['confidence']>=.8 and self.latest_letter['label'] in CLASSES[:5]:
                self.letter_last=timestamp
            super().observe(packed,timestamp,ok,width,height)
    engine=ContrastEngine(six,five,number_model=number)
    if caption_factory:engine.caption=caption_factory()
    c=json.loads((PREVIOUS/'candidate.json').read_text())
    if sha(PREVIOUS/'model.npz')!=c['model_sha256']:raise ValueError('Base component changed')
    with np.load(PREVIOUS/'model.npz',allow_pickle=False) as f:engine.number_model={k:f[k] for k in f.files}
    engine.number_classes=c['classes'];engine.five,engine.five_config=load(PREVIOUS/'letters/candidate.json',True)
    return engine

def evaluate(engine,small,trial):
    if trial['phase']=='sequence_eval':return dict(actual=engine.finish(int(small['timestamps_ms'][-1])+1),reference=trial['prompt'],verified_asl=False,used_for_training=False)
    result=predict(small,engine.contrast,engine.contrast_config)
    return dict(result,reference=trial['label'],raw_correct=result['predicted_label']==trial['label'],
        automatic_correct=result['accepted'] and result['predicted_label']==trial['label'],used_for_training=False,verified_asl=False)

def summary(records):
    # Score the first fresh attempt, never cherry-pick a successful retry.
    first={}
    for r in records:
        if r.get('phase')=='eval' and 'evaluation' in r:first.setdefault(r['trial_id'],r)
    rows=list(first.values());scored=[r['evaluation'] for r in rows];accepted=[r for r in scored if r.get('accepted')]
    reviewed=[r for r in rows if 'manual_correct' in r]
    return dict(trials=len(scored),raw_accuracy=sum(r.get('raw_correct',False) for r in scored)/len(scored) if scored else None,
        automatic_acceptance_rate=len(accepted)/len(scored) if scored else None,
        automatic_accepted_accuracy=sum(r.get('raw_correct',False) for r in accepted)/len(accepted) if accepted else None,
        manual_reviewed=len(reviewed),manual_acceptance_rate=sum(r['manual_correct'] for r in reviewed)/len(reviewed) if reviewed else None,
        verified_asl_accuracy=None,unseen_signer_accuracy=None,used_for_training=False,
        confusion={c:{p:sum(r.get('reference')==c and r.get('predicted_label')==p for r in scored) for p in CLASSES} for c in CLASSES})

if __name__=='__main__':
    import argparse
    from focused_repair_live import run
    p=argparse.ArgumentParser();p.add_argument('--session',type=Path,required=True);p.add_argument('--resume',action='store_true');p.add_argument('--free-only',action='store_true');p.add_argument('--camera',type=int,default=0);args=p.parse_args()
    if not args.session.resolve().is_relative_to((ROOT/'dataset/phase3/private_personal_sequence').resolve()):raise ValueError('Private folder required')
    import sys
    run(args.session.resolve(),args.resume,args.camera,args.free_only,profile=sys.modules[__name__])
