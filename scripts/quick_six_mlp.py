"""One bounded TRAIN-only confidence-learning repair; originals never overwritten.

Personal, self-reported labels. No practice/exam data is used to fit/select weights.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from quick_six_core import CLASSES
from word40_eval_core import atomic_json,sha


def probabilities(x,q):
    x=np.asarray(x,np.float32)
    if x.ndim==1:x=x[None]
    if x.shape[1]!=1375 or not np.isfinite(x).all():raise ValueError('1375 finite sequence features required')
    a=np.clip((x-q['mean'])/q['std'],-5,5);h=np.maximum(a@q['w1']+q['b1'],0)
    z=h@q['w2']+q['b2'];z-=z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
    return p.astype(np.float32)


def event(value,q):
    p=probabilities(value,q)[0];order=np.argsort(-p,kind='stable');i=int(order[0]);confidence=float(p[i]);margin=float(p[i]-p[order[1]])
    return dict(predicted_label=CLASSES[i],raw_prediction=CLASSES[i],confidence=confidence,margin=margin,probabilities=p.tolist(),
        accepted=bool(confidence>=.6 and margin>=.15 and i<6),negative=bool(confidence>=.6 and margin>=.15 and i>=6))


def load(folder):
    c=json.loads((folder/'candidate.json').read_text())
    if c['classes']!=CLASSES or sha(folder/'model.npz')!=c['model_sha256']:raise ValueError('Six-sign model/labels identity differs')
    with np.load(folder/'model.npz',allow_pickle=False) as f:q={k:f[k] for k in f.files}
    return q,c


def train(session,output,seconds=15):
    if output.exists():raise FileExistsError('Prior model preserved')
    state=json.loads((session/'session.json').read_text());records=[r for r in state['records'] if r['phase']=='train' and r.get('training_confirmed') and r.get('quality_eligible')]
    x=[];y=[];pins={str((session/'session.json').resolve()):sha(session/'session.json')}
    for r in records:
        p=session/r['descriptor_path']
        if sha(p)!=r['descriptor_sha256']:raise ValueError('TRAIN descriptor changed')
        x.append(np.load(p,allow_pickle=False));y.append(CLASSES.index(r['expected']));pins[str(p.resolve())]=sha(p)
    x=np.stack(x);y=np.asarray(y);counts=np.bincount(y,minlength=8)
    if np.any(counts<2):raise ValueError('Need two confirmed TRAIN clips for each of all eight classes')
    rng=np.random.default_rng(74);mean=x.mean(0);std=np.maximum(x.std(0),.1);a=np.clip((x-mean)/std,-5,5)
    q=dict(mean=mean.astype(np.float32),std=std.astype(np.float32),
        w1=(rng.standard_normal((1375,32))*np.sqrt(2/1375)).astype(np.float32),b1=np.zeros(32,np.float32),
        w2=(rng.standard_normal((32,8))*np.sqrt(1/32)).astype(np.float32),b2=np.zeros(8,np.float32))
    keys=('w1','b1','w2','b2');m={k:np.zeros_like(q[k]) for k in keys};v={k:np.zeros_like(q[k]) for k in keys}
    history=[];start=time.perf_counter();consecutive=0
    for epoch in range(1,301):
        z=a@q['w1']+q['b1'];h=np.maximum(z,0);logits=h@q['w2']+q['b2'];logits-=logits.max(1,keepdims=True)
        p=np.exp(logits);p/=p.sum(1,keepdims=True);loss=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-8)).mean())
        accuracy=float((p.argmax(1)==y).mean());history.append(dict(epoch=epoch,train_loss=loss,train_accuracy=accuracy))
        consecutive=consecutive+1 if loss<.02 and accuracy==1 else 0
        if consecutive>=5 or time.perf_counter()-start>=seconds:break
        delta=p.copy();delta[np.arange(len(y)),y]-=1;delta/=len(y);dh=(delta@q['w2'].T)*(z>0)
        gradients=dict(w2=h.T@delta+1e-4*q['w2'],b2=delta.sum(0),w1=a.T@dh+1e-4*q['w1'],b1=dh.sum(0))
        for k in keys:
            m[k]=.9*m[k]+.1*gradients[k];v[k]=.999*v[k]+.001*gradients[k]**2
            q[k]-=.003*(m[k]/(1-.9**epoch))/(np.sqrt(v[k]/(1-.999**epoch))+1e-8)
    output.mkdir(parents=True);(output/'.gitignore').write_text('*\n')
    with (output/'model.npz').open('xb') as f:np.savez_compressed(f,**q)
    actual=probabilities(x,q);train_accuracy=float((actual.argmax(1)==y).mean())
    atomic_json(output/'labels.json',dict(index_to_class=CLASSES,class_to_index={n:i for i,n in enumerate(CLASSES)},status='PERSONAL_UNVERIFIED'))
    atomic_json(output/'candidate.json',dict(version='PERSONAL_SIX_MLP1375_v1_EXPERIMENTAL',classes=CLASSES,input=[None,1375],
        model_sha256=sha(output/'model.npz'),threshold=.6,margin=.15,train_accuracy=train_accuracy,training_clips=len(y),
        count_per_class={n:int(counts[i]) for i,n in enumerate(CLASSES)},epochs=len(history),elapsed_seconds=time.perf_counter()-start,
        training_only=True,practice_exam_used=False,independent_accuracy=None,calibrated_confidence=False,source_pins=pins,
        preprocessing='quick_six_core.descriptor -> TRAIN mean/std (floor .1) -> clip[-5,5] -> Dense32ReLU -> Dense8softmax',
        at_location='Personal fist rotation, palm/location uncertain; unverified ASL',frozen_baseline_changed=False))
    atomic_json(output/'history.json',history)
    assert all(sha(Path(p))==h for p,h in pins.items())
    print(json.dumps(dict(model=str(output),train_accuracy=train_accuracy,epochs=len(history),seconds=time.perf_counter()-start,
        fresh_accuracy=None,practice_exam_used=False),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--session',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();train(a.session,a.output)
