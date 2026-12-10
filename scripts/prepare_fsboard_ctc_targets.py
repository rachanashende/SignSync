"""Prepare character targets from fresh Tasks sequences, without training.

Vocabulary is learned from TRAIN transcripts only. Preserve case, punctuation,
spaces and repeated characters. No guessed character-to-frame alignment.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def vocabulary(rows):
    characters=sorted({c for row in rows if row['split']=='train' for c in row['text']})
    return dict(blank_id=0,unknown_id=1,characters={c:i+2 for i,c in enumerate(characters)},
        source='TRAIN transcripts only',normalization='NONE; exact Unicode code points')


def encode(text,mapping):
    if not isinstance(text,str) or not text:raise ValueError('Nonempty official transcript required')
    ids=[mapping['characters'].get(c,1) for c in text]
    return ids,len(ids)+sum(a==b for a,b in zip(ids,ids[1:])),sum(i==1 for i in ids)


def prepare(manifest,output):
    root=(ROOT/'dataset/model_ready/FSBOARD_TASKS_RGB_v1').resolve()
    if not manifest.resolve().is_relative_to(root):raise ValueError('Fresh Tasks dataset required; native Arrow coordinates prohibited')
    rows=json.loads(manifest.read_text());seen=set();signers={s:set() for s in ('train','val')}
    for row in rows:
        if row['split'] not in signers:raise ValueError('Only TRAIN/VAL allowed')
        if row['video_id'] in seen:raise ValueError('Duplicate source ID')
        seen.add(row['video_id']);signers[row['split']].add(row['signer_id'])
    if signers['train']&signers['val']:raise ValueError('Signer leakage')
    mapping=vocabulary(rows);targets=[]
    for row in rows:
        if row['status'] not in ('EXTRACTED','REUSED'):continue
        path=ROOT/row['geometry_path']
        if not path.resolve().is_relative_to(root):raise ValueError('Unexpected feature path')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=row['geometry_sha256']:raise ValueError('Feature integrity mismatch')
        with np.load(path,allow_pickle=False) as z:
            frames=len(z['timestamps_ms'])
            if z['features'].shape!=(frames,454) or z['features'].dtype!=np.float32 or not np.isfinite(z['features']).all():raise ValueError('Invalid geometry features')
            for key in ('text','split','signer_id'):
                if z[key].item()!=row[key]:raise ValueError('Source alignment mismatch: '+key)
            valid=float(z['hand_geometry_valid'].any(axis=1).mean())
        ids,minimum,oov=encode(row['text'],mapping)
        targets.append(dict(video_id=row['video_id'],split=row['split'],signer_id=row['signer_id'],text=row['text'],
            geometry_path=row['geometry_path'],geometry_sha256=digest,target_ids=ids,target_length=len(ids),
            ctc_minimum_output_frames=minimum,source_frames=frames,oov_characters=oov,either_hand_geometry_rate=valid,
            ctc_feasible_without_temporal_downsampling=frames>=minimum,engineering_flags=row.get('quality',[]),
            supervision='OFFICIAL_SEQUENCE_TRANSCRIPT; not frame-aligned letters',
            semantics='Character occurrence does not prove a particular static/dynamic articulation'))
    summary=dict(records=len(targets),splits=dict(Counter(r['split'] for r in targets)),
        signer_counts={s:len(v) for s,v in signers.items()},characters=len(mapping['characters']),
        infeasible=[r['video_id'] for r in targets if not r['ctc_feasible_without_temporal_downsampling']],
        oov_by_split={s:sum(r['oov_characters'] for r in targets if r['split']==s) for s in signers},
        warning='Future encoder downsampling changes CTC feasibility; no model or training performed')
    if output.exists():raise FileExistsError('Existing targets preserved; choose a new version')
    output.mkdir(parents=True)
    for name,value in [('tokenizer.json',mapping),('targets.json',targets),('summary.json',summary)]:
        with (output/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.manifest,a.output),indent=2))


if __name__=='__main__':main()
