"""Bounded personal confusion repair. No old models, TEST or evaluation fitting."""
import argparse,json,random,time,shutil
from pathlib import Path
import numpy as np
import motion_contrast_repair as contrast
from word40_eval_core import atomic_json,sha
from collect_geometry_trials import inflate
from word_geometry_motion import convert
from owner_five_letters import load,hand_shape_features
from five_letter_core import CLASSES as LETTERS
from compositional_captions import FlexibleCaptions

ROOT=contrast.ROOT;CLASSES=contrast.CLASSES+['TODAY','ME','ARRIVE','EIGHT','MORNING','COLLEGE']
HINTS=dict(contrast.HINTS,TODAY='Use your practiced two-handed TODAY sign near the body, not chest pointing or ARRIVE. Both hands visible.',
 ME='Point to your own chest with index finger; keep shoulders and the whole hand visible. This replaces the uncertain ME sample.',
 M='M: thumb beneath THREE fingers. Show thumb/finger relationship; hold, then slight natural angle change, then relax.',
 T='T: thumb between index and middle fingers, not beneath three fingers. Hold, slight angle change, then relax.')
def summary(records):
    result=contrast.summary(records);first={}
    for r in records:
        if r.get('phase')=='eval' and 'evaluation' in r:first.setdefault(r['trial_id'],r['evaluation'])
    result['confusion']={c:{p:sum(r.get('reference')==c and r.get('predicted_label')==p for r in first.values()) for p in CLASSES+['<other>','<blank>','UNAVAILABLE']} for c in CLASSES}
    return result
OLD=ROOT/'dataset/phase3/private_personal_sequence/tm_caption_20261210_v1/model'

def plan():
    labels=['TODAY','M','T','S','THIRTY','AT_LOCATION','ME','T','M','TODAY']
    result=[dict(trial_id=f'r{i+1:02}',label=c,seconds=3.,phase='train') for i,c in enumerate(labels)]
    test=['TODAY','ME','M','T','S','THREE','THIRTY','AT_LOCATION','IDLE'];random.Random(109).shuffle(test)
    for c in test:result.append(dict(trial_id=f'r{len(result)+1:02}',label=c,seconds=3.,phase='eval'))
    for text in ['BMSIT','MSTTBI','AT BMSIT','ARRIVE EIGHT THIRTY MORNING','TODAY ME AT COLLEGE BMSIT / ARRIVE EIGHT THIRTY MORNING']:
        result.append(dict(trial_id=f'r{len(result)+1:02}',label='SEQUENCE',prompt=text,seconds=22. if '/' in text else 13.,phase='sequence_eval'))
    return result

def train_dense(x,y,classes,seed):
    x=np.asarray(x,np.float32);y=np.asarray(y,np.int64)
    if x.ndim!=2 or not np.isfinite(x).all() or len(y)!=len(x) or set(y)!=set(range(len(classes))):raise ValueError('Complete finite TRAIN labels required')
    mean=x.mean(0);std=np.maximum(x.std(0),.05);a=np.clip((x-mean)/std,-5,5);rng=np.random.default_rng(seed)
    q=dict(mean=mean,std=std,w1=(rng.normal(size=(x.shape[1],32))*np.sqrt(2/x.shape[1])).astype(np.float32),b1=np.zeros(32,np.float32),
        w2=(rng.normal(size=(32,len(classes)))*.1).astype(np.float32),b2=np.zeros(len(classes),np.float32))
    keys=('w1','b1','w2','b2');m={k:np.zeros_like(q[k]) for k in keys};v={k:np.zeros_like(q[k]) for k in keys};history=[];start=time.perf_counter()
    for epoch in range(1,301):
        z=a@q['w1']+q['b1'];h=np.maximum(z,0);logits=h@q['w2']+q['b2'];logits-=logits.max(1,keepdims=True);p=np.exp(logits);p/=p.sum(1,keepdims=True)
        loss=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-8)).mean());history.append(dict(epoch=epoch,loss=loss,train_accuracy=float((p.argmax(1)==y).mean())))
        if (epoch>=40 and loss<.02) or time.perf_counter()-start>6:break
        d=p.copy();d[np.arange(len(y)),y]-=1;d/=len(y);dh=(d@q['w2'].T)*(z>0)
        g=dict(w2=h.T@d+1e-4*q['w2'],b2=d.sum(0),w1=a.T@dh+1e-4*q['w1'],b1=dh.sum(0))
        for k in keys:
            m[k]=.9*m[k]+.1*g[k];v[k]=.999*v[k]+.001*g[k]**2;q[k]-=.003*(m[k]/(1-.9**epoch))/(np.sqrt(v[k]/(1-.999**epoch))+1e-8)
    return q,history

def circle_turn(small):
    z=convert(inflate(small),int(small['width']),int(small['height']));p=z['hand_body_xy'][:,1,0];v=z['hand_body_valid'][:,1];t=z['timestamps_ms']
    d=np.diff(p,axis=0);good=v[1:]&v[:-1]&(np.diff(t)<=250)&(np.linalg.norm(d,axis=1)>.002)
    angles=[]
    for i in range(1,len(d)):
        if good[i] and good[i-1]:angles.append(np.arctan2(float(d[i-1,0]*d[i,1]-d[i-1,1]*d[i,0]),float(np.dot(d[i-1],d[i]))))
    return abs(float(np.sum(angles)))

def fit_session(session,output):
    if output.exists():raise FileExistsError('Previous candidate preserved')
    examples=[];pins={}
    for folder in [session,ROOT/'dataset/phase3/private_personal_sequence/motion_contrast_20261210_v1',ROOT/'dataset/phase3/private_personal_sequence/focused_20261210_v1']:
        for r in json.loads((folder/'session.json').read_text())['records']:
            if r.get('phase')!='train' or not r.get('confirmed') or not r.get('usable') or r['label'] not in CLASSES:continue
            p=folder/r['path']
            if sha(p)!=r['sha256']:raise ValueError('TRAIN source changed')
            examples.append((p,r['label']));pins[str(p.resolve())]=sha(p)
    folder=ROOT/'dataset/phase3/private_quick_six/owner_20261209_v1'
    for r in json.loads((folder/'session.json').read_text())['records']:
        if r.get('phase')=='train' and r.get('training_confirmed') and r.get('quality_eligible') and r['expected'] in ('ARRIVE','OTHER','IDLE','EIGHT','MORNING','COLLEGE'):
            p=folder/r['path']
            if sha(p)!=r['sha256']:raise ValueError('Working TRAIN anchor changed')
            examples.append((p,r['expected']));pins[str(p.resolve())]=sha(p)
    if any(sum(c==name for p,c in examples)<2 for name in CLASSES):raise ValueError('Need two confirmed TRAIN sources/class; uncertain clips must be retaken, never guessed')
    x=[];y=[];pairx=[];pairy=[];motion={c:[] for c in CLASSES};turns=[]
    for path,label in examples:
        with np.load(path,allow_pickle=False) as f:small={k:f[k] for k in f.files}
        value,quality,m=contrast.features(small);x.append(value);y.append(CLASSES.index(label));motion[label].append(m)
        if label=='AT_LOCATION':turns.append(circle_turn(small))
        if label in ('M','T','B','S','I','THREE','OTHER'):
            z=convert(inflate(small),int(small['width']),int(small['height']));t=z['timestamps_ms'];valid=z['hand_geometry_valid'][:,1]&(t>=t[0]+350)&(t<=t[-1]-200)
            a=z['hand_geometry_xyz'][valid,1].reshape(-1,63)[::2]
            from tm_caption_repair import rotated_geometry
            views=[a]+[rotated_geometry(a,d) for d in (-10,10)] if label in ('M','T') else [a]
            for a in views:
                pairx.extend(hand_shape_features(a));pairy.extend([['M','T','OTHER'].index(label) if label in ('M','T') else 2]*len(a))
    q,history=train_dense(x,y,CLASSES,110)
    if (session/'model/tm_pair.npz').exists():
        with np.load(session/'model/tm_pair.npz',allow_pickle=False) as f:pair={k:f[k] for k in f.files}
        ph=json.loads((session/'model/pair_history.json').read_text())
    else:pair,ph=train_dense(pairx,pairy,['M','T','OTHER'],111)
    floors={c:np.maximum(np.min(np.asarray(motion[c])[:,[1,3,5]],axis=0)*.5,1e-4).tolist() for c in ('THIRTY','AT_LOCATION')}
    output.mkdir();(output/'.gitignore').write_text('*\n')
    with (output/'contrast.npz').open('xb') as f:np.savez_compressed(f,**q)
    with (output/'tm_pair.npz').open('xb') as f:np.savez_compressed(f,**pair)
    config=dict(version='FINAL_TARGETED_PERSONAL1959_v3',classes=CLASSES,model_sha256=sha(output/'contrast.npz'),pair_sha256=sha(output/'tm_pair.npz'),
        motion_floors=floors,circle_floor=max(min(turns)*.5,.1),strict_motion=True,threshold=.8,margin=.25,source_pins=pins,eval_used_for_training=False,
        source_examples=[dict(path=str(p.resolve()),label=c,split='train',sha256=sha(p)) for p,c in examples],
        pair_labels=['M','T','OTHER'],pair_input=288,verified_asl=False,previous_models_changed=False)
    atomic_json(output/'candidate.json',config);atomic_json(output/'history.json',history);atomic_json(output/'pair_history.json',ph)
    shutil.copytree(OLD/'letters',output/'letters')
    c=json.loads((output/'letters/candidate.json').read_text());c['model']=str((output/'letters/hand_mlp.npz').resolve());atomic_json(output/'letters/candidate.json',c)
    assert all(sha(Path(p))==h for p,h in pins.items())
    atomic_json(output/'training_complete.json',dict(model_sha256=config['model_sha256'],pair_sha256=config['pair_sha256'],eval_used_for_training=False))
    print('Frozen targeted overlay and T/M pair TRAIN fits:',history[-1],ph[-1],flush=True)

def motion_gate(label,m,config,turn):
    if label=='THIRTY':return bool(m[1]>=config['motion_floors'][label][0])
    if label=='AT_LOCATION':
        floor=config['motion_floors'][label]
        return bool(m[3]>=floor[1] and m[5]>=floor[2] and turn>=config['circle_floor'])
    return True

def event(small,q,config):
    value,quality,m=contrast.features(small);p=contrast.probabilities(value,q)[0];order=np.argsort(-p);i=int(order[0]);label=config['classes'][i]
    gate=motion_gate(label,m,config,circle_turn(small) if label=='AT_LOCATION' else 0.)
    accepted=bool(p[i]>=.8 and p[i]-p[order[1]]>=.25 and (quality['either_hand_rate']>=.5 or label=='IDLE') and gate)
    return dict(predicted_label=label,confidence=float(p[i]),margin=float(p[i]-p[order[1]]),accepted=accepted,probabilities=p.tolist(),motion=m.tolist(),motion_gate_passed=gate,quality=quality)

def blend(base,pair):
    result=base.copy()
    for j in range(len(base)):
        if int(base[j].argmax()) not in (3,6):continue
        mass=base[j,3]+base[j,6]
        result[j,3]=mass*pair[j,0];result[j,6]=mass*pair[j,1];result[j,1]+=mass*pair[j,2]
    return result

def install(engine,output):
    active=output.parent/'active_model.json'
    if active.exists():
        selected=json.loads(active.read_text());output=Path(selected['path'])
        if sha(output/'contrast.npz')!=selected['sha256']:raise ValueError('Selected overlay hash mismatch')
    c=json.loads((output/'candidate.json').read_text())
    if sha(output/'contrast.npz')!=c['model_sha256'] or sha(output/'tm_pair.npz')!=c['pair_sha256']:raise ValueError('Candidate hashes changed')
    with np.load(output/'contrast.npz',allow_pickle=False) as f:engine.contrast={k:f[k] for k in f.files}
    with np.load(output/'tm_pair.npz',allow_pickle=False) as f:pair={k:f[k] for k in f.files}
    original,engine.five_config=load(output/'letters/candidate.json',True)
    class PairHand:
        side=original.side
        def predict(self,x):
            waiting=getattr(engine,'input_timestamp',-1)>=0 and not getattr(engine,'letter_lock',False) and (getattr(engine,'input_timestamp',-1)<=getattr(engine,'letter_block_until',-1) or getattr(engine,'input_timestamp',-1)>getattr(engine,'fspell_ready_until',-1))
            if waiting:
                p=np.zeros((len(x),7),np.float32);p[:,0]=1;return p
            return blend(original.predict(x),contrast.probabilities(hand_shape_features(x),pair))
    engine.five=PairHand();engine.contrast_config=c

def make_engine(six,five,number):
    from clause_stream_engine import ClauseEngine
    from quick_six_webcam import make_payload
    from focused_repair_core import route_with_support
    class FinalEngine(ClauseEngine):
        def reset(self):
            super().reset();self.caption=FlexibleCaptions();self.letter_lock=False;self.letter_block_until=-1;self.fspell_ready_until=-1;self.input_timestamp=-1
        def observe(self,packed,timestamp,ok,width,height):
            self.input_timestamp=timestamp
            if self.burst:
                self.letter_lock=True
                released=getattr(self.letter_decoder,'released_since',None)
                if self.letters_status=='OTHER_OR_RELEASE' and released is not None and timestamp-released>=250:
                    text=''.join(self.burst)
                    if len(text)>=2:self.caption.push(text,'letters',min(self.burst_scores))
                    self.burst=[];self.burst_scores=[];self.letter_lock=False
                else:self.letter_last=timestamp
            super().observe(packed,timestamp,ok,width,height)
            if not self.burst:self.letter_lock=False
        def poll(self,timestamp):
            if self.future is not None and self.future.done():
                e=self.future.result();c=e.get('contrast',{})
                # Apply task state only on the camera thread after freshness checks.
                if not self.input_idle and e['start_ms']>self.discard_before and c.get('accepted'):
                    if c['predicted_label'] in LETTERS[2:]:self.fspell_ready_until=e['end_ms']+700
                    elif not self.letter_lock:self.letter_block_until=e['end_ms']+350;self.fspell_ready_until=-1
            super().poll(timestamp)
        def infer(self,segment,width,height):
            start=time.perf_counter();small=make_payload([(t,p,ok) for t,(p,ok) in segment['frames']],width,height)
            c=event(small,self.contrast,self.contrast_config)
            word=dict(accepted=False,status='NOT_NEEDED_FOR_CONFIDENT_TARGET_OVERLAY')
            if c['accepted'] and c['predicted_label'] not in ('OTHER','IDLE'):
                label=c['predicted_label'];r=dict(accepted=False,status='STATIC_LETTER_EVIDENCE') if label in 'BMSIT' else dict(accepted=True,token=label,confidence=c['confidence'],source='targeted_overlay',status='PERSONAL_TARGETED_EVIDENCE')
                if label not in 'BMSIT':
                    if getattr(self,'letter_lock',False):r=dict(accepted=False,status='ACTIVE_FINGERSPELLING_CONFLICT')
                six=c
            else:
                six=self._six(segment['frames'],width,height)
                if six.get('accepted') and six.get('predicted_label') in ('TODAY','ME','ARRIVE','THREE','THIRTY','AT_LOCATION'):six=dict(six,accepted=False,status='TARGETED_AGREEMENT_REQUIRED')
                if six.get('accepted'):r=dict(accepted=True,token=six['predicted_label'],confidence=six['confidence'],source='six',status='UNCHANGED_WORKING_COMPONENT')
                else:
                    try:word=self.word.predict_segment(segment,self.model,self.names,self.scale,width,height)
                    except Exception as error:word=dict(accepted=False,status='WORD_ERROR',error=str(error))
                    if word.get('predicted_label','').upper() in ('TODAY','ME','ARRIVE'):word=dict(word,accepted=False,status='TARGETED_AGREEMENT_REQUIRED')
                    r=route_with_support(word,six,self.number_classes)
            if getattr(self,'letter_lock',False) and r.get('accepted'):r=dict(accepted=False,status='ACTIVE_FINGERSPELLING_CONFLICT')
            return dict(kind='segment',segment_id=segment['segment_id'],start_ms=segment['start_ms'],end_ms=segment['end_ms'],word=word,six=six,contrast=c,routed=r,compute_ms=(time.perf_counter()-start)*1000)
    engine=FinalEngine(six,five,number_model=contrast.PREVIOUS);engine.caption=FlexibleCaptions();engine.letter_lock=False;engine.letter_block_until=-1;engine.fspell_ready_until=-1;engine.input_timestamp=-1;return engine

def evaluate(engine,small,trial):
    if trial['phase']=='sequence_eval':return dict(actual=engine.finish(int(small['timestamps_ms'][-1])+1),reference=trial['prompt'],used_for_training=False,verified_asl=False)
    r=event(small,engine.contrast,engine.contrast_config)
    if trial['label'] in LETTERS[2:]:
        z=convert(inflate(small),int(small['width']),int(small['height']));t=z['timestamps_ms'];side=engine.five.side
        valid=z['hand_geometry_valid'][:,side]&(t>=t[0]+350)&(t<=t[-1]-200)
        if valid.any():
            p=engine.five.predict(z['hand_geometry_xyz'][valid,side].reshape(-1,63)).mean(0);order=np.argsort(-p);i=int(order[0])
            r=dict(predicted_label=LETTERS[i],confidence=float(p[i]),accepted=bool(p[i]>=.8 and p[i]-p[order[1]]>=.25 and i>=2),
                temporal_overlay=r,model_lane='ACTUAL_MERGED_LETTER_MODEL')
        else:r=dict(predicted_label='UNAVAILABLE',confidence=0.,accepted=False,temporal_overlay=r)
    return dict(r,reference=trial['label'],raw_correct=r['predicted_label']==trial['label'],automatic_correct=r['accepted'] and r['predicted_label']==trial['label'],used_for_training=False)

if __name__=='__main__':
    from focused_repair_live import run
    import sys
    p=argparse.ArgumentParser();p.add_argument('--session',type=Path,required=True);p.add_argument('--resume',action='store_true');p.add_argument('--free-only',action='store_true');p.add_argument('--camera',type=int,default=0);a=p.parse_args()
    if not a.session.resolve().is_relative_to((ROOT/'dataset/phase3/private_personal_sequence').resolve()):raise ValueError('Private session required')
    run(a.session.resolve(),a.resume,a.camera,a.free_only,profile=sys.modules[__name__])
