"""Wait for genuine training, export new overlay + T/M pair, verify locally."""
import argparse,json,subprocess,sys,shutil,time
from pathlib import Path
import numpy as np
from final_targeted_repair import ROOT,blend
from motion_contrast_repair import probabilities
from owner_five_letters import load,hand_shape_features
from collect_geometry_trials import inflate
from word_geometry_motion import convert
from word40_eval_core import sha,atomic_json
from export_motion_contrast import train_sources

def run(session,output):
    if output.exists():raise FileExistsError('Previous delivery preserved')
    base=output/'core_export'
    output.mkdir(parents=True);(output/'.gitignore').write_text('*\n')
    def step(name,args):
        with (output/(name+'.log')).open('x',encoding='utf-8') as f:r=subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=1000)
        if r.returncode:raise RuntimeError(name+' failed; see log; no model/tolerance changes attempted')
    try:
        step('core_export',[sys.executable,str(ROOT/'scripts/export_motion_contrast.py'),'--session',str(session),'--output',str(base)])
        model=session/'model'
        if (session/'active_model.json').exists():model=Path(json.loads((session/'active_model.json').read_text())['path'])
        config=json.loads((model/'candidate.json').read_text());stage=output/'tm_pair';stage.mkdir()
        with np.load(model/'tm_pair.npz',allow_pickle=False) as f:q={k:f[k] for k in f.files}
        original,c=load(model/'letters/candidate.json',True);cases=[]
        examples=train_sources(session,config)
        for label in ('M','T','B','S','I','THREE','OTHER'):
            r=next(r for r in examples if r['split']=='train' and r['label']==label);p=Path(r['path'])
            if sha(p)!=r['sha256']:raise ValueError('TRAIN probe changed')
            with np.load(p,allow_pickle=False) as f:small={k:f[k] for k in f.files}
            z=convert(inflate(small),int(small['width']),int(small['height']));valid=np.flatnonzero(z['hand_geometry_valid'][:,original.side])
            if not len(valid):raise ValueError('No valid TRAIN hand probe')
            i=int(valid[len(valid)//2]);g=z['hand_geometry_xyz'][i,original.side].reshape(1,63);x=hand_shape_features(g)
            old=original.predict(g);pair=probabilities(x,q);merged=blend(old,pair)
            cases.append(dict(id=p.stem,split='train',source_sha256=sha(p),hand=small['right_hand_landmarks'][i].tolist(),width=int(small['width']),height=int(small['height']),
                base_normalized=((x-original.parameters['mean'])/original.parameters['std'])[0].tolist(),
                pair_normalized=np.clip((x-q['mean'])/q['std'],-5,5)[0].tolist(),base_probabilities=old[0].tolist(),pair_probabilities=pair[0].tolist(),merged_probabilities=merged[0].tolist()))
        atomic_json(stage/'probes.json',dict(cases=cases,atol=1e-4,scope='Real TRAIN raw hand -> both models -> probability-preserving blend; numerical parity only'))
        atomic_json(stage/'normalization.json',{k:q[k].tolist() for k in ('mean','std')});atomic_json(stage/'base_normalization.json',{k:original.parameters[k].tolist() for k in ('mean','std')})
        atomic_json(stage/'weights.json',{k:q[k].tolist() for k in ('w1','b1','w2','b2')});atomic_json(stage/'labels.json',dict(index_to_class=['M','T','OTHER']))
        runtime=json.loads((base/'letters/runtime.json').read_text());runtime['model_dir']=str((stage/'tfjs').resolve());atomic_json(stage/'runtime.json',runtime)
        shutil.copytree(base/'letters/tfjs',stage/'base')
        shutil.copyfile(ROOT/'scripts/five_hand_preprocess.js',stage/'five_hand_preprocess.js')
        converter=(ROOT/'scripts/export_five_tfjs.cjs').read_text().replace('units:7','units:3');(stage/'convert.cjs').write_text(converter,encoding='utf-8')
        parity='''(function(root){const node=typeof module!=='undefined'&&module.exports,prep=node?require('./five_hand_preprocess.js'):root.FiveHandPreprocess;
async function infer(tf,base){const get=async p=>(await fetch(base+'/'+p)).json();const [probes,norm,bnorm]=await Promise.all(['probes.json','normalization.json','base_normalization.json'].map(get));
const model=await tf.loadLayersModel(base+'/tfjs/model.json'),old=await tf.loadLayersModel(base+'/base/model.json');const cases=[];let maxInputError=0,maxAbsError=0;
for(const r of probes.cases){const a=prep.preprocess(r.hand,r.width,r.height,norm).features.map(v=>Math.max(-5,Math.min(5,v))),b=prep.preprocess(r.hand,r.width,r.height,bnorm).features;
const predict=async(m,x)=>{const t=tf.tensor2d(x,[1,288]),y=m.predict(t),v=Array.from(await y.data());t.dispose();y.dispose();return v;};
const p=await predict(model,a),bp=await predict(old,b),merged=bp.slice();const winner=bp.indexOf(Math.max(...bp));if([3,6].includes(winner)){const mass=Math.fround(bp[3]+bp[6]);merged[3]=Math.fround(mass*p[0]);merged[6]=Math.fround(mass*p[1]);merged[1]=Math.fround(merged[1]+Math.fround(mass*p[2]));}
const diff=(x,y)=>Math.max(...x.map((v,i)=>Math.abs(v-y[i]))),ie=Math.max(diff(a,r.pair_normalized),diff(b,r.base_normalized)),error=Math.max(diff(p,r.pair_probabilities),diff(bp,r.base_probabilities),diff(merged,r.merged_probabilities));
maxInputError=Math.max(maxInputError,ie);maxAbsError=Math.max(maxAbsError,error);cases.push({id:r.id,passed:ie<=1e-4&&error<=1e-4,inputError:ie,probabilityError:error});}
model.dispose();old.dispose();return {passed:cases.length===7&&cases.every(c=>c.passed),cases,maxInputError,maxAbsError,backend:tf.getBackend(),recognitionAccuracy:null};}
if(node)module.exports={infer};else root.QuickSixParity={infer};})(globalThis);'''
        (stage/'parity_checks.js').write_text(parity,encoding='utf-8')
        runner=(ROOT/'scripts/final_delivery_parity.cjs').read_text().replace("'preprocess.mjs']","'preprocess.mjs','five_hand_preprocess.js','normalization.json','base_normalization.json']")
        mapping="const bg=JSON.parse(fs.readFileSync(path.join(folder,'base/model.json')));files.set('/base/model.json',path.join(folder,'base/model.json'));for(const g of bg.weightsManifest)for(const n of g.paths)files.set('/base/'+n,path.join(folder,'base',n));\n"
        runner=runner.replace('let finish;',mapping+'let finish;');(stage/'run_parity.cjs').write_text(runner,encoding='utf-8')
        browser=(base/'contrast/browser.html').read_text().replace('<script src="parity_checks.js">','<script src="five_hand_preprocess.js"></script><script src="parity_checks.js">');(stage/'browser.html').write_text(browser,encoding='utf-8')
        step('pair_export',['node',str(stage/'convert.cjs'),str(stage)])
        for mode in ('node','browser'):step('pair_'+mode,['node',str(stage/'run_parity.cjs'),str(stage),mode,'cpu'])
        files={str(p.relative_to(output)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.rglob('*') if p.is_file() and 'profile_' not in str(p)}
        atomic_json(output/'SHA256_manifest.json',dict(files=files,holistic_landmarker_task_sha256=sha(ROOT/'models/holistic_landmarker.task'),transfer_authorized=False))
        atomic_json(output/'job.json',dict(stage='EXPORTED_NODE_BROWSER_RAW_TO_MERGED_PARITY_PASSED',transferred=False,recognition_accuracy=None))
    except Exception as error:atomic_json(output/'job.json',dict(stage='BLOCKED',error=str(error),transferred=False));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--session',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.session.resolve(),a.output.resolve())
