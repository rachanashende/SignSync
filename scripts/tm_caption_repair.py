"""T/M-only output-head repair and fresh tests; original artifacts are preserved."""
import argparse,json,random,shutil
from pathlib import Path
import numpy as np
import motion_contrast_repair as contrast
from word40_eval_core import atomic_json,sha
from owner_five_letters import load,raw_geometry
from focused_repair_core import head_fit
from collect_geometry_trials import inflate
from word_geometry_motion import convert
from five_letter_core import CLASSES as LETTERS
from compositional_captions import FlexibleCaptions

ROOT=contrast.ROOT
SOURCE=ROOT/'dataset/phase3/private_personal_sequence/motion_contrast_20261210_v1'
CLASSES=contrast.CLASSES;HINTS=contrast.HINTS
summary=contrast.summary;evaluate=contrast.evaluate;install=contrast.install

def plan():
    rng=random.Random(108);letters=list('BMSIT');rng.shuffle(letters)
    result=[dict(trial_id=f't{i+1:02}',label=c,seconds=2.5,phase='eval') for i,c in enumerate(letters)]
    randomized=list('TMMBSI');rng.shuffle(randomized)
    for text in ['BMSIT',''.join(randomized),'AT BMSIT','8:30 AM']:
        result.append(dict(trial_id=f't{len(result)+1:02}',label='SEQUENCE',prompt=text,seconds=14.,phase='sequence_eval'))
    return result

def make_engine(six,five,number):return contrast.make_engine(six,five,number,caption_factory=FlexibleCaptions)

def rotated_geometry(x,degrees):
    """Small TRAIN-only viewing-angle augmentation; never mirror or change digits."""
    a=np.deg2rad(degrees);rotation=np.asarray([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]],np.float32)
    points=np.asarray(x,np.float32).reshape(-1,21,3)@rotation.T
    scale=np.sqrt(np.mean(np.sum(points[:,[5,9,13,17],:2]**2,axis=-1),axis=1))
    return (points/np.maximum(scale[:,None,None],1e-4)).reshape(-1,63).astype(np.float32)

def fit_session(session,output):
    if output.exists():raise FileExistsError('Prior candidate preserved')
    model,c=load(SOURCE/'model/letters/candidate.json',True);x=[];y=[];pins={};counts={}
    def add(a,label):
        if not len(a):return
        k=LETTERS.index(label) if label in LETTERS else 1
        # Actual holds vary naturally; extra rotations are clearly synthetic TRAIN augmentation.
        views=[a]+[rotated_geometry(a,d) for d in (-12,12)] if label in ('T','M') else [a]
        for view in views:x.extend(view);y.extend([k]*len(view))
        counts[label]=counts.get(label,0)+len(a)
    for folder in [SOURCE,ROOT/'dataset/phase3/private_personal_sequence/focused_20261210_v1']:
        for r in json.loads((folder/'session.json').read_text())['records']:
            if r.get('phase')!='train' or not r.get('confirmed') or not r.get('usable') or r['label'] not in list('BMSIT')+['OTHER','THREE']:continue
            p=folder/r['path']
            if sha(p)!=r['sha256']:raise ValueError('Confirmed TRAIN source changed')
            with np.load(p,allow_pickle=False) as f:small={k:f[k] for k in f.files}
            z=convert(inflate(small),int(small['width']),int(small['height']));t=z['timestamps_ms'];valid=z['hand_geometry_valid'][:,model.side]&(t>=t[0]+350)&(t<=t[-1]-200)
            add(z['hand_geometry_xyz'][valid,model.side].reshape(-1,63)[::2],r['label']);pins[str(p.resolve())]=sha(p)
    old=ROOT/'dataset/phase3/private_five_letters/owner_merged_s_v1'
    for r in json.loads((old/'manifest.json').read_text())['records']:
        if r.get('split')!='train' or r.get('kind')!='pose' or r.get('review_status')!='SELF_REPORTED_CONFIRMED':continue
        p=old/r['path']
        if sha(p)!=r['sha256']:raise ValueError('Prior letter TRAIN changed')
        z=raw_geometry(p);t=z['timestamps_ms'];valid=z['hand_geometry_valid'][:,model.side]&(t>=t[0]+350)&(t<=t[-1]-200)
        add(z['hand_geometry_xyz'][valid,model.side].reshape(-1,63)[::3],r['prompt']);pins[str(p.resolve())]=sha(p)
    if min(counts.get(c,0) for c in ('T','M'))<10:raise ValueError('Not enough genuine T/M TRAIN frames')
    q,history=head_fit(x,y,model.parameters,list(LETTERS),['T','M'],shape=True)
    for k in ('mean','std','w1','b1'):np.testing.assert_array_equal(q[k],model.parameters[k])
    untouched=[i for i,c in enumerate(LETTERS) if c not in ('T','M')]
    np.testing.assert_array_equal(q['w2'][:,untouched],model.parameters['w2'][:,untouched])
    np.testing.assert_array_equal(q['b2'][untouched],model.parameters['b2'][untouched])
    output.mkdir(parents=True);(output/'.gitignore').write_text('*\n')
    # Motion specialist and working component model remain bit-identical.
    for name in ('contrast.npz','candidate.json'):shutil.copyfile(SOURCE/'model'/name,output/name)
    letters=output/'letters';letters.mkdir()
    with (letters/'hand_mlp.npz').open('xb') as f:np.savez_compressed(f,**q,side=np.asarray(model.side))
    atomic_json(letters/'candidate.json',dict(c,model=str((letters/'hand_mlp.npz').resolve()),sha256=sha(letters/'hand_mlp.npz')))
    atomic_json(letters/'history.json',history)
    atomic_json(output/'tm_training.json',dict(source_pins=pins,source_frame_counts=counts,updated_output_columns=['T','M'],
        augmentation='TRAIN only: original and +/-12 degree Y rotations, renormalized palm scale; not additional genuine recordings',
        frozen_encoder=True,non_TM_logits_unchanged=True,probabilities_may_change=True,fresh_eval_used=False,
        epochs=len(history),last_train_metrics=history[-1],verified_asl_accuracy=None))
    assert all(sha(Path(p))==h for p,h in pins.items())
    print('T/M-only TRAIN update saved. Fresh randomized tests remain separate.',history[-1],flush=True)

if __name__=='__main__':
    from focused_repair_live import run
    import sys
    p=argparse.ArgumentParser();p.add_argument('--session',type=Path,required=True);p.add_argument('--resume',action='store_true');p.add_argument('--free-only',action='store_true');p.add_argument('--camera',type=int,default=0);args=p.parse_args()
    folder=args.session.resolve()
    if not folder.is_relative_to((ROOT/'dataset/phase3/private_personal_sequence').resolve()):raise ValueError('Private session required')
    run(folder,args.resume,args.camera,args.free_only,profile=sys.modules[__name__])
