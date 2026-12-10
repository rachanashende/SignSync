"""Small hand-geometry prototype classifier; personal development, not general ASL.

Train on confirmed static trials only. Freeze before opening sequence evaluation.
No dictionary, name restriction, frame-label inference or frozen-model changes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from five_letter_core import CLASSES,LetterAccumulator
from phase3_metrics import sequence_metrics
from word_geometry_motion import convert

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,data):
    with path.open('x') as f:json.dump(data,f,indent=2,allow_nan=False)


def raw_geometry(path):
    with np.load(path,allow_pickle=False) as f:r={k:f[k] for k in f.files}
    if r['schema_version'].item()!='PRIVATE_HAND_ONLY_v1':raise ValueError('Hand-only collection schema required')
    n=len(r['timestamps_ms']);r['frame_indices']=np.arange(n,dtype=np.int64)
    r['pose_landmarks']=np.zeros((n,33,3),np.float32);r['pose_present']=np.zeros(n,bool)
    return convert(r,int(r['width']),int(r['height']))


class PrototypeClassifier:
    def __init__(self,centers,labels,temperature,side):
        if centers.ndim!=2 or centers.shape[1]!=63 or len(labels)!=len(centers) or not np.isfinite(centers).all():raise ValueError('Invalid prototypes')
        if np.asarray(labels).shape!=(len(centers),) or set(labels)!={1,2,3,4,5,6} or side not in (0,1):raise ValueError('All five letters, OTHER and a fixed anatomical side required')
        if not np.isfinite(temperature) or temperature<=0:raise ValueError('Positive finite TRAIN temperature required')
        self.centers=centers;self.labels=labels;self.temperature=max(float(temperature),.001);self.side=int(side)

    def predict(self,x):
        x=np.asarray(x,dtype=np.float32).reshape(-1,63)
        if not np.isfinite(x).all():raise ValueError('Nonfinite hand features')
        distances=np.mean((x[:,None,:]-self.centers[None,:,:])**2,axis=2)
        logits=np.full((len(x),7),-1000.,np.float64)
        for k in range(1,7):
            if not np.any(self.labels==k):raise ValueError('Missing trained class')
            logits[:,k]=-distances[:,self.labels==k].min(1)/self.temperature
        logits-=logits.max(1,keepdims=True);p=np.exp(logits);p/=p.sum(1,keepdims=True)
        return p.astype(np.float32)


def hand_shape_features(x):
    """Raw geometry plus rigid-rotation-invariant distances and bend cosines."""
    x=np.asarray(x,np.float32).reshape(-1,63);p=x.reshape(-1,21,3)
    a,b=np.triu_indices(21,1);dist=np.linalg.norm(p[:,a]-p[:,b],axis=2)
    angles=[]
    for finger in ((0,1,2,3,4),(0,5,6,7,8),(0,9,10,11,12),(0,13,14,15,16),(0,17,18,19,20)):
        for j in range(1,4):
            u=p[:,finger[j-1]]-p[:,finger[j]];v=p[:,finger[j+1]]-p[:,finger[j]]
            angles.append(np.sum(u*v,axis=1)/np.maximum(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1),1e-6))
    return np.concatenate([x,dist,np.stack(angles,axis=1)],axis=1)


class HandMLP:
    """Small NumPy softmax classifier; TRAIN standardization, no dependencies."""
    def __init__(self,parameters,side):self.parameters=parameters;self.side=side
    def predict(self,x):
        q=self.parameters;x=np.asarray(x,dtype=np.float32).reshape(-1,63)
        if str(q.get('feature_mode','raw'))=='shape':x=hand_shape_features(x)
        x=(x-q['mean'])/q['std']
        hidden=np.maximum(x@q['w1']+q['b1'],0);logits=hidden@q['w2']+q['b2']
        logits-=logits.max(1,keepdims=True);p=np.exp(logits);p/=p.sum(1,keepdims=True)
        if 's_w' in q:
            # Independently supervised S-vs-rest evidence, never an expected label.
            # Non-S winners are bit-for-bit unchanged; thresholds are not lowered.
            score=1/(1+np.exp(-np.clip(x@q['s_w']+q['s_b'],-30,30)))
            use=(p.argmax(1)==4)&(score>=.8)
            updated=p*((1-score)/np.maximum(1-p[:,4],1e-7))[:,None]
            updated[:,4]=score;p=np.where(use[:,None],updated,p)
        return p


def fit_mlp(x,y,vx,vy,side,feature_mode='raw'):
    if feature_mode=='shape':x=hand_shape_features(x);vx=hand_shape_features(vx)
    rng=np.random.default_rng(70);mean=x.mean(0);std=np.maximum(x.std(0),.05)
    x=(x-mean)/std;vx=(vx-mean)/std
    dimension=x.shape[1]
    q=dict(w1=(rng.standard_normal((dimension,32))*np.sqrt(2/dimension)).astype(np.float32),b1=np.zeros(32,np.float32),
           w2=(rng.standard_normal((32,7))*np.sqrt(1/32)).astype(np.float32),b2=np.zeros(7,np.float32))
    first={k:np.zeros_like(v) for k,v in q.items()};second={k:np.zeros_like(v) for k,v in q.items()}
    step=0;best=float('inf');best_q=None;stale=0;history=[]
    def ce(a,b):
        h=np.maximum(a@q['w1']+q['b1'],0);l=h@q['w2']+q['b2'];l-=l.max(1,keepdims=True);p=np.exp(l);p/=p.sum(1,keepdims=True)
        return float(-np.log(np.maximum(p[np.arange(len(b)),b],1e-8)).mean())
    for epoch in range(1,151):
        order=rng.permutation(len(x))
        for start in range(0,len(order),32):
            ids=order[start:start+32];a=x[ids];b=y[ids];z=a@q['w1']+q['b1'];h=np.maximum(z,0)
            l=h@q['w2']+q['b2'];l-=l.max(1,keepdims=True);p=np.exp(l);p/=p.sum(1,keepdims=True)
            p[np.arange(len(ids)),b]-=1;p/=len(ids);dh=(p@q['w2'].T)*(z>0)
            g=dict(w2=h.T@p+1e-4*q['w2'],b2=p.sum(0),w1=a.T@dh+1e-4*q['w1'],b1=dh.sum(0));step+=1
            for k in q:
                first[k]=.9*first[k]+.1*g[k];second[k]=.999*second[k]+.001*g[k]**2
                q[k]-=.003*(first[k]/(1-.9**step))/(np.sqrt(second[k]/(1-.999**step))+1e-8)
        loss=ce(vx,vy);history.append(dict(epoch=epoch,train_loss=ce(x,y),dev_loss=loss))
        if loss<best-1e-5:best=loss;best_q={k:v.copy() for k,v in q.items()};stale=0
        else:stale+=1
        if stale>=20:break
    best_q.update(mean=mean.astype(np.float32),std=std.astype(np.float32))
    if feature_mode=='shape':best_q['feature_mode']=np.asarray('shape')
    return HandMLP(best_q,side),history


def train(session,output,model='prototypes'):
    session=session.resolve();manifest=session/'manifest.json'
    if not session.is_relative_to((ROOT/'dataset/phase3/private_five_letters').resolve()):raise ValueError('Private own-hand capture only')
    if output.exists():raise FileExistsError('Prior output preserved')
    state=json.loads(manifest.read_text());latest={r['trial_id']:r for r in state['records']}
    rows=list(latest.values());confirmed=[r for r in rows if r['review_status']=='SELF_REPORTED_CONFIRMED']
    static=[r for r in confirmed if r['kind']=='pose' and r['split'] in ('train','dev')]
    if any(sum(r['split']==s and r['prompt']==c for r in static)<minimum for s,minimum in [('train',2),('dev',1)] for c in ('B','M','S','I','T','OTHER')):
        raise ValueError('Need >=2 confirmed TRAIN trials and >=1 DEV trial for every letter and OTHER; incomplete/unsure data are not relabelled')
    pins={str(manifest):sha(manifest)};data={}
    for r in static:
        p=(session/r['path']).resolve()
        if not p.is_relative_to(session) or sha(p)!=r['sha256']:raise ValueError('Capture integrity mismatch')
        pins[str(p)]=r['sha256'];data[r['trial_id']]=raw_geometry(p)
    # Select the hand carrying class-dependent shape changes, not merely the
    # hand with most detections (a visible resting hand can win coverage).
    separation=[]
    for candidate_side in (0,1):
        class_centers=[]
        for label in ('OTHER','B','M','S','I','T'):
            observations=[]
            for r in static:
                if r['split']=='train' and r['prompt']==label:
                    z=data[r['trial_id']];mask=z['hand_geometry_valid'][:,candidate_side]
                    if mask.any():observations.extend(z['hand_geometry_xyz'][mask,candidate_side].reshape(-1,63))
            if len(observations)<8:break
            class_centers.append(np.mean(observations,axis=0))
        separation.append(float(np.var(class_centers,axis=0).sum()) if len(class_centers)==6 else -1.)
    if max(separation)<=0:raise ValueError('No consistently tracked hand with TRAIN class variation')
    side=int(np.argmax(separation))
    def samples(r):
        z=data[r['trial_id']];t=z['timestamps_ms'];valid=z['hand_geometry_valid'][:,side]
        keep=valid&(t>=t[0]+250)&(t<=t[-1]-150)
        return z['hand_geometry_xyz'][keep,side].reshape(-1,63)
    centers=[];labels=[];within=[];usable=[];quarantine=[]
    for r in static:
        x=samples(r)
        if len(x)<8:quarantine.append(dict(trial_id=r['trial_id'],reason='Fewer than8 valid centered hand observations'));continue
        usable.append(r)
        if r['split']=='train':
            center=x.mean(0);centers.append(center);labels.append(1 if r['prompt']=='OTHER' else CLASSES.index(r['prompt']))
            within.extend(np.mean((x-center)**2,axis=1).tolist())
    labels=np.asarray(labels,np.int64);centers=np.asarray(centers,np.float32)
    if any(np.count_nonzero(labels==k)<2 for k in range(1,7)):raise ValueError('Need two usable TRAIN trials per class after tracking validation; never invent samples')
    classifier=PrototypeClassifier(centers,labels,max(float(np.percentile(within,90)),.001),side)
    history=[]
    if model in ('mlp','shape_mlp'):
        def split_data(split):
            a=[];b=[]
            for r in usable:
                if r['split']==split:
                    x=samples(r);a.extend(x);b.extend([1 if r['prompt']=='OTHER' else CLASSES.index(r['prompt'])]*len(x))
            if not a:raise ValueError('No usable training/development observations')
            return np.asarray(a,np.float32),np.asarray(b,np.int64)
        classifier,history=fit_mlp(*split_data('train'),*split_data('dev'),side,'shape' if model=='shape_mlp' else 'raw')
    output.mkdir(parents=True);(output/'.gitignore').write_text('*\n')
    model_path=output/('hand_mlp.npz' if model in ('mlp','shape_mlp') else 'prototypes.npz')
    with model_path.open('xb') as f:
        if model in ('mlp','shape_mlp'):np.savez_compressed(f,**classifier.parameters,side=np.asarray(side))
        else:np.savez_compressed(f,centers=centers,labels=labels,temperature=np.asarray(classifier.temperature),side=np.asarray(side))
    if history:write(output/'training_history.json',history)
    frozen=sha(model_path);dev=[];confusion=np.zeros((7,7),np.int64)
    for r in static:
        if r['split']!='dev':continue
        x=samples(r);truth=1 if r['prompt']=='OTHER' else CLASSES.index(r['prompt'])
        p=classifier.predict(x) if len(x)>=8 else None
        pred=int(p.mean(0).argmax()) if p is not None else 0
        mean=p.mean(0) if p is not None else None
        order=np.argsort(mean) if mean is not None else None
        accepted=bool(mean is not None and mean[order[-1]]>=.8 and mean[order[-1]]-mean[order[-2]]>=.25)
        if p is not None:
            for k in p.argmax(1):confusion[truth,int(k)]+=1
        dev.append(dict(trial_id=r['trial_id'],reference=r['prompt'],predicted=CLASSES[pred],frames=len(x),
                        correct=pred==truth,accepted=accepted,accepted_correct=accepted and pred==truth,
                        frame_accuracy=float(np.mean(p.argmax(1)==truth)) if p is not None else None))
    per_letter={c:dict(clips=sum(r['reference']==c for r in dev),
                       clip_accuracy=float(np.mean([r['correct'] for r in dev if r['reference']==c])) if any(r['reference']==c for r in dev) else None,
                       abstention_aware_clip_accuracy=float(np.mean([r['accepted_correct'] for r in dev if r['reference']==c])) if any(r['reference']==c for r in dev) else None,
                       frame_accuracy=float(confusion[i,i]/confusion[i].sum()) if confusion[i].sum() else None)
                for i,c in enumerate(CLASSES) if i>=2}
    # Model and smoothing policy frozen before opening any sequence-eval features.
    write(output/'freeze.json',dict(model_sha256=frozen,hand_side='left' if side==0 else 'right',
        hand_selection='TRAIN-only between-class intrinsic-shape variation',hand_separation_scores=separation,
        temperature=getattr(classifier,'temperature',None),threshold=.8,margin=.25,hold_ms=250,release_ms=250,
        selection=('TRAIN-only feature normalization and supervised Dense32/ReLU/Dense7, Adam .003 seed70 batch32 L2 .0001 max150epochs patience20 selected by DEV cross entropy; no sequence tuning' if model in ('mlp','shape_mlp') else 'TRAIN prototypes and within-TRAIN variance only; no tuning against DEV or sequence evaluation'),
        feature_mode='shape288' if model=='shape_mlp' else 'raw63'))
    seq=[];costs=[]
    for r in confirmed:
        if r['split']!='sequence_eval':continue
        p=(session/r['path']).resolve()
        if not p.is_relative_to(session) or sha(p)!=r['sha256']:raise ValueError('Sequence source changed')
        pins[str(p)]=r['sha256'];z=raw_geometry(p);x=z['hand_geometry_xyz'][:,side].reshape(-1,63)
        started=time.perf_counter();prob=classifier.predict(x);costs.append((time.perf_counter()-started)*1000/max(len(x),1))
        decoder=LetterAccumulator();events=[]
        for j,t in enumerate(z['timestamps_ms']):
            char=decoder.update(int(t),prob[j],bool(z['hand_geometry_valid'][j,side]))
            if char:events.append(dict(timestamp_ms=int(t),letter=char))
        seq.append(dict(trial_id=r['trial_id'],reference=r['observed_reference'],prediction=decoder.text(),events=events))
    metrics=sequence_metrics([r['reference'] for r in seq],[r['prediction'] for r in seq])
    expected_sequences=sum(t.get('kind')=='sequence' for t in state['plan'])
    eligible=(all(v['clips']>=2 and v['abstention_aware_clip_accuracy']>=.9 for v in per_letter.values()) and len(seq)>=6 and len(seq)==expected_sequences and metrics['exact_match']>=.8 and metrics['error_rate']<=.1)
    candidate=dict(schema='OWNER_FIVE_LETTERS_MLP_v1' if model in ('mlp','shape_mlp') else 'OWNER_FIVE_LETTERS_PROTOTYPES_v1',model=str(model_path.resolve()),sha256=frozen,
                   input_shape=[None,63],classes=CLASSES,hand_side=side,release_eligible=bool(eligible),
                   scope='Single beginner signer, self-reported development only; no expert or unseen-signer accuracy',
                   frozen_word_contract_changed=False)
    write(output/'candidate.json',candidate)
    result=dict(per_letter=per_letter,dev_clip_predictions=dev,sequence_predictions=seq,sequence_metrics=metrics,
                confirmed_sequence_trials=len(seq),expected_sequence_trials=expected_sequences,quarantine=quarantine,
                tracking_hand='left' if side==0 else 'right',classifier_per_frame_compute_ms=float(np.median(costs)) if costs else None,
                inference_scope='Batch replay of actual webcam landmarks; not physical end-to-end display latency',
                release_eligible=bool(eligible),verified_asl_accuracy=None,independent_signer=False,
                sequence_evaluation_scope='Development comparison, not independent final evaluation; same sequence cohort may have prior prototype results')
    write(output/'results.json',result);write(output/'source_pins.json',pins)
    if sha(model_path)!=frozen or any(sha(Path(p))!=h for p,h in pins.items()):raise ValueError('Protected input/model changed')
    print(json.dumps(result,indent=2))


def load(candidate,experimental=False):
    config=json.loads(candidate.read_text());path=Path(config['model'])
    if config['schema'] not in ('OWNER_FIVE_LETTERS_PROTOTYPES_v1','OWNER_FIVE_LETTERS_MLP_v1') or config['classes']!=list(CLASSES) or sha(path)!=config['sha256']:raise ValueError('Five-letter model identity/order differs')
    if not config['release_eligible'] and not experimental:raise ValueError('Five-letter validation gates not passed; explicit experimental use only')
    with np.load(path,allow_pickle=False) as f:
        if config['schema']=='OWNER_FIVE_LETTERS_MLP_v1':model=HandMLP({k:f[k] for k in ('mean','std','w1','b1','w2','b2','feature_mode','s_w','s_b') if k in f.files},int(f['side']))
        else:model=PrototypeClassifier(f['centers'],f['labels'],float(f['temperature']),int(f['side']))
    return model,config


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--session',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',choices=['prototypes','mlp','shape_mlp'],default='prototypes')
    train(**vars(p.parse_args()))
