"""Local-only exact hand-MLP weight bridge and real hand-frame parity probes."""
import argparse
import json
from pathlib import Path
import numpy as np
from owner_five_letters import ROOT,load,raw_geometry,hand_shape_features,write,sha


def stage(candidate,session,output):
    if output.exists():raise FileExistsError('Prior stage preserved')
    if not session.resolve().is_relative_to((ROOT/'dataset/phase3/private_five_letters').resolve()):raise ValueError('Private hand TRAIN/DEV sources only')
    model,config=load(candidate,True);q=model.parameters
    if 's_w' in q:raise ValueError('Verifier branch needs a distinct graph exporter; do not silently omit it')
    if str(q.get('feature_mode'))!='shape':raise ValueError('This export version requires exact shape288 preprocessing')
    rows=json.loads((session/'manifest.json').read_text())['records'];chosen=[]
    for split in ('train','dev'):
        for label in ('B','M','S','I','T','OTHER'):
            eligible=[r for r in rows if r['split']==split and r['prompt']==label and r['review_status']=='SELF_REPORTED_CONFIRMED']
            if eligible:chosen.append(eligible[0])
    for r in rows:
        if r['split']=='dev' and r['prompt']=='S' and r not in chosen:chosen.append(r)
    fixtures=[]
    for r in chosen:
        path=session/r['path']
        if sha(path)!=r['sha256']:raise ValueError('Source changed')
        z=raw_geometry(path);valid=np.flatnonzero(z['hand_geometry_valid'][:,model.side])
        if not len(valid):continue
        i=int(valid[len(valid)//2]);geo=z['hand_geometry_xyz'][i,model.side].reshape(1,63)
        with np.load(path,allow_pickle=False) as f:
            raw=f[('left_hand' if model.side==0 else 'right_hand')+'_landmarks'][i].tolist();width=int(f['width']);height=int(f['height'])
        normalized=(hand_shape_features(geo)-q['mean'])/q['std']
        fixtures.append(dict(id=r['trial_id'],source_sha256=r['sha256'],source_split=r['split'],frame=i,
                             observed_label_status='SELF_REPORTED_POSE, not expert frame ground truth',hand=raw,width=width,height=height,
                             geometry=geo[0].tolist(),normalized=normalized[0].tolist(),probabilities=model.predict(geo)[0].tolist()))
    output.mkdir(parents=True);(output/'.gitignore').write_text('*\n')
    write(output/'weights.json',{k:q[k].tolist() for k in ('w1','b1','w2','b2')})
    write(output/'normalization.json',dict(mean=q['mean'].tolist(),std=q['std'].tolist(),feature_mode='shape288'))
    write(output/'labels.json',dict(version='PERSONAL_FIVE_LETTERS_v1_EXPERIMENTAL',index_to_class=config['classes'],
                                  class_to_index={c:i for i,c in enumerate(config['classes'])}))
    write(output/'probes.json',dict(cases=fixtures,atol=1e-4,scope='PRIVATE real TRAIN/DEV hand frames, numerical parity only; no recognition accuracy inference'))
    write(output/'stage_manifest.json',dict(source_candidate=str(candidate),source_candidate_sha256=sha(candidate),model_sha256=config['sha256'],
        input=[None,288],output=[None,7],source_hand='left' if model.side==0 else 'right',fixtures=len(fixtures),
        status='EXPERIMENTAL_FAILED_OVERALL_RECOGNITION_GATES',redistribution='Local only; private fixture/learned-parameter transfer not performed',
        holistic_landmarker_task_sha256=sha(ROOT/'models/holistic_landmarker.task')))
    runtime=json.loads((ROOT/'results/evaluation/final_ml_delivery/run_20261208_v2/471/runtime.json').read_text())
    write(output/'runtime.json',dict(runtime,model_dir=str((output/'tfjs').resolve())))
    print(json.dumps(dict(output=str(output),real_fixtures=len(fixtures),source_model_sha256=config['sha256']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--session',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    stage(**vars(p.parse_args()))
