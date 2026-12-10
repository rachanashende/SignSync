"""Local-only exact motion1959 and updated hand288 exports; no installation."""
import argparse,json,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from motion_contrast_repair import features,probabilities,CLASSES,ROOT
from collect_geometry_trials import inflate
from word40_eval_core import sha,atomic_json

def train_sources(session,config):
    if config.get('source_examples'):return config['source_examples']
    pins=config.get('source_pins',{});result=[]
    folders=[session,ROOT/'dataset/phase3/private_personal_sequence/motion_contrast_20261210_v1',ROOT/'dataset/phase3/private_personal_sequence/focused_20261210_v1',ROOT/'dataset/phase3/private_quick_six/owner_20261209_v1']
    for folder in folders:
        if not (folder/'session.json').exists():continue
        for r in json.loads((folder/'session.json').read_text())['records']:
            confirmed=r.get('confirmed') and r.get('usable') or r.get('training_confirmed') and r.get('quality_eligible')
            if r.get('phase')!='train' or not confirmed:continue
            p=(folder/r['path']).resolve();h=sha(p)
            if pins.get(str(p))==h:result.append(dict(path=str(p),label=r.get('label',r.get('expected')),split='train',sha256=h))
    return result

def run(session,output):
    if output.exists():raise FileExistsError('Previous export preserved')
    output.mkdir(parents=True);(output/'.gitignore').write_text('*\n')
    def step(name,cmd):
        with (output/(name+'.log')).open('x',encoding='utf-8') as f:r=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=180)
        if r.returncode:raise RuntimeError(name+' failed; inspect log. No model/tolerance changes.')
    try:
        begin=time.perf_counter()
        while not (session/'model/letters/candidate.json').exists():
            if time.perf_counter()-begin>900:raise TimeoutError('No completed new model; not exporting a substitute')
            time.sleep(2)
        model=session/'model'
        if (session/'active_model.json').exists():model=Path(json.loads((session/'active_model.json').read_text())['path'])
        c=json.loads((model/'candidate.json').read_text())
        classes=c['classes']
        examples=train_sources(session,c)
        if sha(model/'contrast.npz')!=c['model_sha256']:raise ValueError('Contrast identity mismatch')
        with np.load(model/'contrast.npz',allow_pickle=False) as f:q={k:f[k] for k in f.files}
        stage=output/'contrast';stage.mkdir();cases=[]
        capture=ROOT/'dataset/phase3/private_personal_sequence/motion_contrast_20261210_v1'
        rows=json.loads((capture/'session.json').read_text())['records']
        for label in classes:
            if examples:
                r=next(r for r in examples if r['split']=='train' and r['label']==label);p=Path(r['path'])
            else:
                r=next(r for r in rows if r['phase']=='train' and r['label']==label and r.get('confirmed') and r.get('usable'));p=capture/r['path']
            if sha(p)!=r['sha256']:raise ValueError('TRAIN probe changed')
            with np.load(p,allow_pickle=False) as f:small={k:f[k] for k in f.files}
            value,quality,motion=features(small);raw=inflate(small);frames=[]
            for i,t in enumerate(raw['timestamps_ms']):
                frame={k:v[i].tolist() for k,v in raw.items() if k.endswith('_landmarks') or k.endswith('_present')};frame.update(timestamp_ms=int(t),inference_ok=bool(raw['inference_ok'][i]));frames.append(frame)
            cases.append(dict(id=r.get('trial_id',p.stem),source_sha256=sha(p),split='train',frames=frames,width=int(small['width']),height=int(small['height']),
                descriptor=value.tolist(),normalized=np.clip((value-q['mean'])/q['std'],-5,5).tolist(),probabilities=probabilities(value,q)[0].tolist()))
        atomic_json(stage/'weights.json',{k:q[k].tolist() for k in ('w1','b1','w2','b2')})
        atomic_json(stage/'normalization.json',{k:q[k].tolist() for k in ('mean','std')})
        atomic_json(stage/'labels.json',dict(index_to_class=classes,class_to_index={c:i for i,c in enumerate(classes)}))
        atomic_json(stage/'decision_config.json',c)
        atomic_json(stage/'probes.json',dict(cases=cases,atol=1e-4,scope='Real confirmed TRAIN probes, numerical parity only, not accuracy'))
        for name in ('quick_six_preprocess.mjs','component_motion_preprocess.mjs','motion_contrast_preprocess.mjs'):
            text=(ROOT/'scripts'/name).read_text().replace("'../handoff/experimental_stream_v1/run_20261206_v1/preprocess.mjs'","'./static_reference.mjs'")
            (stage/name).write_text(text,encoding='utf-8')
        shutil.copyfile(ROOT/'handoff/experimental_stream_v1/run_20261206_v1/preprocess.mjs',stage/'static_reference.mjs')
        runtime=json.loads((ROOT/'results/evaluation/final_ml_delivery/run_20261208_v2/471/runtime.json').read_text());runtime['model_dir']=str((stage/'tfjs').resolve());atomic_json(stage/'runtime.json',runtime)
        exporter=(ROOT/'scripts/export_quick_six.cjs').read_text().replace('1375','1959').replace('units:8','units:'+str(len(classes)));(stage/'convert.cjs').write_text(exporter,encoding='utf-8')
        parity=(ROOT/'scripts/quick_six_parity.js').read_text().replace('1375','1959').replace('!==8','!=='+str(len(classes))).replace('cases.length===8','cases.length===probes.cases.length').replace("join(__dirname,'quick_six_preprocess.mjs')","join(__dirname,'motion_contrast_preprocess.mjs')").replace("base+'/quick_six_preprocess.mjs'","base+'/motion_contrast_preprocess.mjs'")
        (stage/'parity_checks.js').write_text(parity,encoding='utf-8')
        runner=(ROOT/'scripts/final_delivery_parity.cjs').read_text().replace("'preprocess.mjs']","'preprocess.mjs','quick_six_preprocess.mjs','component_motion_preprocess.mjs','motion_contrast_preprocess.mjs','static_reference.mjs','normalization.json']")
        (stage/'run_parity.cjs').write_text(runner,encoding='utf-8');shutil.copyfile(ROOT/'results/export_staging/quick_six_20261209_v1/browser.html',stage/'browser.html')
        step('contrast_export',['node',str(stage/'convert.cjs'),str(stage)])
        for mode in ('node','browser'):step('contrast_'+mode,['node',str(stage/'run_parity.cjs'),str(stage),mode,'cpu'])
        letters=output/'letters'
        step('letter_stage',[sys.executable,str(ROOT/'scripts/stage_five_tfjs.py'),'--candidate',str(model/'letters/candidate.json'),'--session',str(ROOT/'dataset/phase3/private_five_letters/owner_merged_s_v1'),'--output',str(letters)])
        for name in ('five_hand_preprocess.js','five_parity_checks.js'):shutil.copyfile(ROOT/'scripts'/name,letters/('parity_checks.js' if name=='five_parity_checks.js' else name))
        atomic_json(letters/'sequences.json',dict(cases=[],scope='No new temporal-controller parity claimed'))
        runner=(ROOT/'scripts/final_delivery_parity.cjs').read_text().replace("'preprocess.mjs']","'preprocess.mjs','five_hand_preprocess.js','normalization.json','sequences.json','labels.json']")
        (letters/'run_parity.cjs').write_text(runner,encoding='utf-8');shutil.copyfile(ROOT/'results/export_staging/five_letters_20261209_s2/browser.html',letters/'browser.html')
        step('letter_export',['node',str(ROOT/'scripts/export_five_tfjs.cjs'),str(letters)])
        for mode in ('node','browser'):step('letter_'+mode,['node',str(letters/'run_parity.cjs'),str(letters),mode,'cpu'])
        shutil.copyfile(ROOT/'scripts/compositional_captions.mjs',output/'compositional_captions.mjs')
        from compositional_captions import compose
        inputs=[['ME','AT_LOCATION','COLLEGE'],['TODAY','ME','AT_LOCATION','COLLEGE'],['YOU','AT_LOCATION','HOME'],['EIGHT','THIRTY','MORNING'],['THREE','THIRTY','MORNING'],['ME','NEED','WATER'],['HELLO'],['ME'],[]]
        gold=[]
        for tokens in inputs:
            events=[dict(token=t,source='six',confidence=.9) for t in tokens];gold.append(dict(events=events,expected=compose(events)))
        for name in ('BMSIT','TMMBSI','SIBMT'):
            events=[dict(token=name,source='letters',confidence=.9)];gold.append(dict(events=events,expected=compose(events)))
        atomic_json(output/'caption_cases.json',gold)
        (output/'caption_parity.mjs').write_text("import fs from 'node:fs';import {compose} from './compositional_captions.mjs';const cases=JSON.parse(fs.readFileSync(new URL('./caption_cases.json',import.meta.url)));for(const c of cases)if(JSON.stringify(compose(c.events))!==JSON.stringify(c.expected))throw Error('Caption mismatch');console.log(JSON.stringify({passed:true,cases:cases.length}));",encoding='utf-8')
        step('caption_parity',['node',str(output/'caption_parity.mjs')])
        files={str(p.relative_to(output)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.rglob('*') if p.is_file() and 'profile_' not in str(p)}
        atomic_json(output/'SHA256_manifest.json',dict(files=files,holistic_landmarker_task_sha256=sha(ROOT/'models/holistic_landmarker.task'),transfer='LOCAL ONLY; no permission inferred for private probes, weights or learned normalization'))
        atomic_json(output/'job.json',dict(stage='MODEL_AND_PREPROCESSING_NODE_BROWSER_PARITY_PASSED',caption_parity=True,recognition_accuracy=None,transferred=False))
    except Exception as error:
        atomic_json(output/'job.json',dict(stage='BLOCKED',error=f'{type(error).__name__}: {error}',transferred=False));raise
    print('LOCAL_EXPORT_AND_PARITY_COMPLETE',str(output),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--session',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();run(args.session.resolve(),args.output.resolve())
