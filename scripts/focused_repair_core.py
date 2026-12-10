"""Narrow personal output-head repair; never fit from free/test predictions."""
import json,time
from pathlib import Path
import numpy as np
from word40_eval_core import atomic_json,sha
from quick_six_core import descriptor
from quick_six_mlp import probabilities
from unified_six_engine import choose

ROOT=Path(__file__).resolve().parents[1]
TARGETS=['TODAY','ME','THIRTY','MORNING','B','M']


def route_with_support(word,personal,classes):
    """An out-of-vocabulary personal classifier cannot veto an accepted word."""
    label=word.get('predicted_label','').upper()
    if word.get('accepted') is True and label not in classes:
        if personal.get('accepted') is True:return dict(accepted=False,status='OUT_OF_SCOPE_POSITIVE_CONFLICT')
        return dict(accepted=True,token=label,confidence=word['confidence'],source='word40',status='WORD_OUTSIDE_PERSONAL_VOCABULARY')
    return choose(word,personal)


def plan():
    labels=['B','TODAY','ME','THIRTY','M','MORNING','ME','B','TODAY','MORNING','M','THIRTY']
    return [dict(trial_id=f'f{i+1:02}',label=label,seconds=2.5) for i,label in enumerate(labels)]


def approved_me_anchor(rows):
    return next((r for r in rows if r.get('split')=='train' and r.get('label')=='me' and float(r.get('hand_geometry_rate',0))>=.5
        and r.get('source_label_status')=='OFFICIAL_SOURCE; USER_APPROVED_CLASS_MAPPING'),None)


def head_fit(x,y,base,classes,active,shape=False,weights=None):
    """Freeze normalization/encoder and all non-target output columns exactly."""
    from owner_five_letters import hand_shape_features
    x=np.asarray(x,np.float32);y=np.asarray(y,np.int64)
    if shape:x=hand_shape_features(x)
    if not len(x) or len(x)!=len(y) or not np.isfinite(x).all():raise ValueError('Finite labelled TRAIN observations required')
    q={k:v.copy() for k,v in base.items()}
    if q['w2'].shape[1]<len(classes):
        rng=np.random.default_rng(78);extra=len(classes)-q['w2'].shape[1]
        q['w2']=np.concatenate([q['w2'],(rng.normal(size=(32,extra))*.01).astype(np.float32)],axis=1)
        q['b2']=np.r_[q['b2'],np.zeros(extra,np.float32)]
    normalized=(x-q['mean'])/q['std']
    if not shape:normalized=np.clip(normalized,-5,5)
    h=np.maximum(normalized@q['w1']+q['b1'],0);indices=[classes.index(c) for c in active]
    mask=np.zeros_like(q['w2']);mask[:,indices]=1;bm=np.zeros_like(q['b2']);bm[indices]=1
    original_w=q['w2'].copy();original_b=q['b2'].copy()
    weights=np.ones(len(y),np.float32) if weights is None else np.asarray(weights,np.float32);weights/=weights.sum()
    m=np.zeros_like(q['w2']);v=m.copy();mb=np.zeros_like(q['b2']);vb=mb.copy();history=[];start=time.perf_counter()
    for epoch in range(1,401):
        z=h@q['w2']+q['b2'];z-=z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
        history.append(dict(epoch=epoch,train_loss=float(-np.sum(weights*np.log(np.maximum(p[np.arange(len(y)),y],1e-8)))),train_accuracy=float((p.argmax(1)==y).mean())))
        if (epoch>=40 and history[-1]['train_loss']<.025) or time.perf_counter()-start>=3:break
        d=p.copy();d[np.arange(len(y)),y]-=1;d*=weights[:,None]
        gw=(h.T@d+.001*(q['w2']-original_w))*mask;gb=d.sum(0)*bm
        m=.9*m+.1*gw;v=.999*v+.001*gw**2;mb=.9*mb+.1*gb;vb=.999*vb+.001*gb**2
        q['w2']-=.01*(m/(1-.9**epoch))/(np.sqrt(v/(1-.999**epoch))+1e-8)
        q['b2']-=.01*(mb/(1-.9**epoch))/(np.sqrt(vb/(1-.999**epoch))+1e-8)
    np.testing.assert_array_equal(q['w1'],base['w1']);np.testing.assert_array_equal(q['b1'],base['b1'])
    np.testing.assert_array_equal(q['w2'][mask==0],original_w[mask==0]);np.testing.assert_array_equal(q['b2'][bm==0],original_b[bm==0])
    return q,history


def fit_session(session,output):
    if output.exists():raise FileExistsError('New model already exists; old models never overwritten')
    state=json.loads((session/'session.json').read_text());new=[r for r in state['records'] if r.get('phase')=='train' and r.get('confirmed') and r.get('usable')]
    counts={name:sum(r['label']==name for r in new) for name in TARGETS}
    me_anchor=None
    if counts['ME']==1:
        manifest=ROOT/'dataset/model_ready/ASL_WORD_GEOM_MOTION_v1/run_20261205_v1/manifest.json'
        me_anchor=approved_me_anchor(json.loads(manifest.read_text()))
    if any(counts[name]<2 for name in TARGETS if name!='ME') or counts['ME']+(me_anchor is not None)<2:
        raise ValueError('Need two genuine labelled sources per failing class; at least one personal ME plus a verified-source TRAIN anchor is allowed. No guessed labels.')
    basefolder=ROOT/'dataset/phase3/private_clause_v2/owner_20261210_v1/number_model'
    config=json.loads((basefolder/'candidate.json').read_text());classes=config['classes']+['TODAY','ME']
    if sha(basefolder/'model.npz')!=config['model_sha256']:raise ValueError('Working model changed')
    with np.load(basefolder/'model.npz',allow_pickle=False) as f:base={k:f[k] for k in f.files}
    x=[];y=[];weights=[];pins={};probes=[]
    if me_anchor is not None:
        from collect_geometry_trials import minimize
        rawpath=Path(me_anchor['source_npz']);featurepath=ROOT/me_anchor['feature_path']
        if sha(rawpath)!=me_anchor['source_npz_sha256'] or sha(featurepath)!=me_anchor['feature_sha256']:raise ValueError('Approved ME TRAIN anchor changed')
        with np.load(rawpath,allow_pickle=False) as f:
            raw={k:f[k] for k in f.files}
            if str(raw['split'].item())!='train' or str(raw['approved_label'].item()).lower()!='me':raise ValueError('ME anchor label/split mismatch')
        with np.load(featurepath,allow_pickle=False) as f:width,height=int(f['width']),int(f['height'])
        small=minimize(raw);small.update(width=np.asarray(width,np.int32),height=np.asarray(height,np.int32));value,quality=descriptor(small)
        if quality['either_hand_rate']<.5:raise ValueError('Approved ME anchor fails existing hand coverage gate')
        x.append(value);y.append(classes.index('ME'));weights.append(1.)
        pins[str(rawpath.resolve())]=sha(rawpath);pins[str(featurepath.resolve())]=sha(featurepath)
    old=ROOT/'dataset/phase3/private_quick_six/owner_20261209_v1'
    for r in json.loads((old/'session.json').read_text())['records']:
        if r['phase']!='train' or not r.get('training_confirmed') or not r.get('quality_eligible') or r['expected']=='THIRTY':continue
        p=old/r['descriptor_path']
        if sha(p)!=r['descriptor_sha256']:raise ValueError('Original TRAIN cache changed')
        x.append(np.load(p,allow_pickle=False));y.append(classes.index(r['expected']));weights.append(3. if r['expected'] in ('ARRIVE','EIGHT','COLLEGE','AT_LOCATION') else 1.);pins[str(p.resolve())]=sha(p)
    contrast=ROOT/'dataset/phase3/private_clause_v2/owner_20261210_v1/number_contrast'
    for r in json.loads((contrast/'manifest.json').read_text())['records']:
        if r['split']!='train' or r.get('review_status')!='SELF_REPORTED_CONFIRMED' or not r.get('complete'):continue
        p=contrast/r['path']
        if sha(p)!=r['sha256']:raise ValueError('Prior number TRAIN changed')
        with np.load(p,allow_pickle=False) as f:value,_=descriptor({k:f[k] for k in f.files})
        x.append(value);y.append(classes.index(r['prompt']));weights.append(1.);pins[str(p.resolve())]=sha(p)
    for r in new:
        p=session/r['path']
        if sha(p)!=r['sha256']:raise ValueError('Focused TRAIN changed')
        pins[str(p.resolve())]=sha(p)
        if r['label'] in ('B','M'):continue
        value=np.load(session/r['descriptor_path'],allow_pickle=False);x.append(value);y.append(classes.index(r['label']));weights.append(3.)
        probes.append(dict(path=str(p.resolve()),sha256=sha(p),token=r['label']))
    q,history=head_fit(x,y,base,classes,['TODAY','ME','THIRTY','MORNING'],weights=weights)
    output.mkdir(parents=True);(output/'.gitignore').write_text('*\n')
    with (output/'model.npz').open('xb') as f:np.savez_compressed(f,**q)
    atomic_json(output/'labels.json',dict(index_to_class=classes,class_to_index={c:i for i,c in enumerate(classes)}))
    atomic_json(output/'candidate.json',dict(classes=classes,model_sha256=sha(output/'model.npz'),version='FOCUSED_FROZEN_ENCODER_HEAD_v4',
        updated_classes=['TODAY','ME','THIRTY','MORNING'],TODAY_policy='Positive TODAY/ARRIVE conflict repaired with genuine personal TODAY TRAIN clips; no forced route',
        raw_working_class_weights_unchanged=['ARRIVE','EIGHT','COLLEGE','AT_LOCATION','THREE','OTHER','IDLE'],encoder_normalization_frozen=True,
        probabilities_can_change='Softmax normalization changes with repaired competing classes; actual live accuracy must be measured',source_pins=pins,
        extra_ME_TRAIN_anchor=me_anchor['source_video_id'] if me_anchor is not None else None,unconfirmed_personal_ME_excluded=True,
        threshold=.6,margin=.15,verified_asl=False,free_test_used_for_training=False))
    atomic_json(output/'history.json',history)
    frozen=[]
    for i,label in enumerate(classes[:len(config['classes'])]):
        if label in ('ARRIVE','EIGHT','COLLEGE','AT_LOCATION'):
            a=np.asarray([v for v,k in zip(x,y) if k==i]);p=probabilities(a,q)
            frozen.append(dict(label=label,train_anchor_count=len(a),new_train_anchor_correct=int((p.argmax(1)==i).sum()),independent_accuracy=False))
    atomic_json(output/'anchor_checks.json',frozen)
    probe_meta=[]
    for i,r in enumerate(probes):
        target=output/f'train_probe_{i:02}.npz';target.write_bytes(Path(r['path']).read_bytes());probe_meta.append(dict(path=target.name,sha256=sha(target),token=r['token'],source_sha256=r['sha256']))
    atomic_json(output/'train_probes.json',probe_meta)
    try:fit_letters(session,new,output/'letters')
    except Exception as error:atomic_json(output/'letter_fallback.json',dict(reason=f'{type(error).__name__}: {error}; original letter model retained'))
    assert all(sha(Path(p))==h for p,h in pins.items())
    atomic_json(output/'training_complete.json',dict(model_sha256=sha(output/'model.npz'),focused_fit_only=True,free_results_not_used=True))
    print(json.dumps(dict(focused_model=str(output),epochs=len(history),train_accuracy=history[-1]['train_accuracy'],fresh_accuracy=None),indent=2),flush=True)


def fit_letters(session,new,output):
    from owner_five_letters import load,raw_geometry
    from collect_geometry_trials import inflate
    from word_geometry_motion import convert
    from five_letter_core import CLASSES
    original,c=load(ROOT/'results/evaluation/five_letters/run_20261209_s2/shape_mlp/candidate.json',True)
    x=[];y=[];weights=[];source=ROOT/'dataset/phase3/private_five_letters/owner_merged_s_v1'
    for r in json.loads((source/'manifest.json').read_text())['records']:
        if r.get('split')!='train' or r.get('kind')!='pose' or r.get('review_status')!='SELF_REPORTED_CONFIRMED':continue
        p=source/r['path']
        if sha(p)!=r['sha256']:raise ValueError('Prior letter TRAIN changed')
        z=raw_geometry(p);t=z['timestamps_ms'];keep=z['hand_geometry_valid'][:,original.side]&(t>=t[0]+250)&(t<=t[-1]-150)
        a=z['hand_geometry_xyz'][keep,original.side].reshape(-1,63)[::2];label=1 if r['prompt']=='OTHER' else CLASSES.index(r['prompt'])
        x.extend(a);y.extend([label]*len(a));weights.extend([2.]*len(a))
    new_frames={name:0 for name in ('B','M')}
    for r in new:
        if r['label'] not in ('B','M'):continue
        with np.load(session/r['path'],allow_pickle=False) as f:small={k:f[k] for k in f.files}
        z=convert(inflate(small),int(small['width']),int(small['height']));t=z['timestamps_ms'];keep=z['hand_geometry_valid'][:,original.side]&(t>=t[0]+200)&(t<=t[-1]-100)
        a=z['hand_geometry_xyz'][keep,original.side].reshape(-1,63);new_frames[r['label']]+=len(a)
        x.extend(a);y.extend([CLASSES.index(r['label'])]*len(a));weights.extend([4.]*len(a))
    if min(new_frames.values())<8:raise ValueError('Too few real tracked B/M frames; retain old letter model')
    q,history=head_fit(x,y,original.parameters,list(CLASSES),['B','M'],shape=True,weights=weights)
    output.mkdir();target=output/'hand_mlp.npz'
    with target.open('xb') as f:np.savez_compressed(f,**q,side=np.asarray(original.side))
    atomic_json(output/'candidate.json',dict(schema='OWNER_FIVE_LETTERS_MLP_v1',model=str(target.resolve()),sha256=sha(target),classes=list(CLASSES),
        input_shape=[None,63],hand_side=original.side,release_eligible=False,scope='B/M output columns only; encoder/normalization and non-B/M logits frozen; probabilities may change',new_BM_frames=new_frames,free_test_used_for_fitting=False))
    atomic_json(output/'history.json',history)
