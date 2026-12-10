"""Fast personal six-gesture prototype. No TensorFlow, prompts in inference or ASL approval."""
import random
import numpy as np
from collect_geometry_trials import inflate
from word_geometry_motion import convert

CLASSES=['MORNING','EIGHT','THIRTY','ARRIVE','AT_LOCATION','COLLEGE','OTHER','IDLE']
VERSION='PERSONAL_SIX_SEQUENCE_PROTOTYPES_v1_EXPERIMENTAL'
HINTS={
 'MORNING':'Watch the MORNING guide: non-dominant forearm level, dominant hand rises. Keep both hands visible.',
 'EIGHT':'Thumb touches middle fingertip. Extend the index, ring and little fingers. Hold clearly.',
 'THIRTY':'Use the practiced ASL 30 movement from the number guide. Do not fingerspell thirty.',
 'ARRIVE':'Flat hands: dominant hand moves forward to contact the stationary non-dominant palm.',
 'AT_LOCATION':'PERSONAL: closed fist with circular rotation. Palm/location uncertain; UNVERIFIED ASL.',
 'COLLEGE':'Loose flat hands: dominant hand circles down to contact the base hand, then rises.',
 'OTHER':'Ordinary non-sign hand movement, e.g. adjust a sleeve. Do not perform a target sign.',
 'IDLE':'Rest naturally without signing. Absent hands must NOT block recording.'}


def make_plan(seed=73):
    rng=random.Random(seed);result=[]
    for phase,rounds in [('train',3),('practice',1),('exam',2)]:
        for rep in range(rounds):
            labels=CLASSES.copy();rng.shuffle(labels)
            for label in labels:result.append(dict(trial_id=f'q{len(result)+1:03}',phase=phase,expected=label,repetition=rep+1,seconds=3.))
    return result


def descriptor(minimal):
    """Native-time quarters, mean/std coordinates, absolute motion and masks.

    Separate from every frozen model contract. Missing channels stay zero in
    geometry; detection fractions distinguish them. No resampling or invented frames.
    """
    raw=inflate(minimal);times=raw['timestamps_ms'];n=len(times)
    if n<8 or times[-1]-times[0]<500 or not np.all(np.diff(times)>0):raise ValueError('Need 8 frames and >=0.5s, with increasing timestamps')
    z=convert(raw,int(minimal['width']),int(minimal['height']))
    x=z['features'][:,:228];bins=np.minimum(((times-times[0])*4//(times[-1]-times[0]+1)).astype(int),3)
    parts=[x[bins==i].mean(0) if np.any(bins==i) else np.zeros(228,np.float32) for i in range(4)]
    parts.extend([x.std(0),np.abs(z['features'][:,228:]).mean(0)])
    masks=np.column_stack([z['hand_detected'],z['pose_detected'],z['inference_ok'],z['hand_geometry_valid'],z['hand_body_valid'],z['body_reference_valid']])
    parts.append(masks.mean(0));value=np.concatenate(parts).astype(np.float32)
    if value.shape!=(1375,) or not np.isfinite(value).all():raise ValueError('Invalid sequence descriptor')
    quality=dict(frames=n,left_hand_rate=float(raw['left_hand_present'].mean()),right_hand_rate=float(raw['right_hand_present'].mean()),
        either_hand_rate=float(z['hand_geometry_valid'].any(1).mean()),pose_rate=float(raw['pose_present'].mean()),inference_errors=int((~raw['inference_ok']).sum()))
    return value,quality


def fit(x,y):
    """TRAIN-only RMS and per-class clip prototypes; fixed temperature, no search."""
    x=np.asarray(x,np.float32);y=np.asarray(y,np.int64)
    if x.ndim!=2 or x.shape[1]!=1375 or len(x)!=len(y) or not np.isfinite(x).all():raise ValueError('Invalid TRAIN descriptors')
    labels=sorted(set(y.tolist()))
    if len(labels)<3 or not {6,7}<=set(labels) or any(np.sum(y==i)<2 for i in labels):raise ValueError('Need >=2 confirmed TRAIN clips/class, including OTHER and IDLE, and at least one target')
    scale=np.maximum(np.sqrt(np.mean(x.astype(np.float64)**2,axis=0)),.05).astype(np.float32)
    normalized=np.clip(x/scale,-10,10)
    centers=np.stack([normalized[y==i].mean(0) for i in labels])
    return dict(scale=scale,centers=centers.astype(np.float32),label_indices=np.asarray(labels,np.int64),temperature=np.asarray(.25,np.float32))


def predict(value,model):
    """No expected-label argument. Untrained classes cannot win."""
    value=np.asarray(value,np.float32)
    if value.shape!=(1375,) or not np.isfinite(value).all():raise ValueError('Invalid sequence descriptor')
    q=np.clip(value/model['scale'],-10,10)
    distances=np.mean((model['centers']-q)**2,axis=1);logits=-distances/float(model['temperature']);logits-=logits.max()
    p=np.exp(logits);p/=p.sum();full=np.zeros(8,np.float32);full[model['label_indices']]=p
    order=np.argsort(-full,kind='stable');index=int(order[0]);confidence=float(full[index]);margin=float(full[index]-full[order[1]])
    return dict(raw_prediction=CLASSES[index],confidence=confidence,margin=margin,probabilities=full.tolist(),
        automatic_accepted=bool(confidence>=.6 and margin>=.15 and index<6),threshold=.6,margin_threshold=.15)


def summarize(records,manual):
    exam=[r for r in records if r['phase']=='exam'];n=len(exam)
    if len({r['trial_id'] for r in exam})!=n:raise ValueError('Duplicate exam attempts prohibited')
    accepted=[r for r in exam if r.get('automatic_accepted')];raw=sum(r.get('raw_prediction')==r['expected'] for r in exam)
    correct=sum(r.get('raw_prediction')==r['expected'] for r in accepted)
    reviewed=[manual[r['record_id']] for r in exam if r['record_id'] in manual]
    targets=[r for r in exam if r['expected'] in CLASSES[:6]]
    negatives=[r for r in exam if r['expected'] in CLASSES[6:]]
    confusion={name:{p:0 for p in CLASSES+['UNAVAILABLE']} for name in CLASSES}
    for r in exam:confusion[r['expected']][r.get('raw_prediction') or 'UNAVAILABLE']+=1
    return dict(exam_trials=n,planned_exam_trials=16,complete=n==16,raw_accuracy=raw/n if n else None,
        automatic_accepted=len(accepted),automatic_acceptance_rate=len(accepted)/n if n else None,
        automatic_accepted_accuracy=correct/len(accepted) if accepted else None,
        automatic_all_attempt_accuracy=correct/n if n else None,manual_reviewed=len(reviewed),
        target_only_raw_accuracy=sum(r.get('raw_prediction')==r['expected'] for r in targets)/len(targets) if targets else None,
        negative_false_acceptance_rate=sum(r.get('automatic_accepted',False) for r in negatives)/len(negatives) if negatives else None,
        per_class=[dict(label=name,trials=sum(r['expected']==name for r in exam),raw_correct=sum(r['expected']==name and r.get('raw_prediction')==name for r in exam)) for name in CLASSES],
        manual_yes=sum(v['correct'] for v in reviewed),manual_acceptance_rate=sum(v['correct'] for v in reviewed)/len(reviewed) if reviewed else None,
        raw_confusion=confusion,verified_asl_accuracy=None,unseen_signer_accuracy=None,
        limitations='Same owner, self-reported isolated gestures. AT semantics unverified. Prototype scores uncalibrated; no continuous or broad time capability claimed.')
