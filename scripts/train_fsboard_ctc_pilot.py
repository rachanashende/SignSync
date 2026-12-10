"""Variable-length CTC development pilot, gated on verified RGB/Tasks data.

Default readiness inspection; --train requires all gates. No TEST, Arrow arrays,
language-model completion or hardcoded phrase outputs. Not a streaming model.
"""
import argparse
import json
from pathlib import Path
import time
import re

import numpy as np
import tensorflow as tf
from acquire_phase3_samples import sha
import phase4_word_ablation as word
from prepare_fsboard_ctc_targets import vocabulary,encode
from phase3_metrics import sequence_metrics


def frame_pack(z,scale):
    x,valid=word.coordinates_and_mask(z)
    values=np.clip(np.where(valid,x/scale,0),-20,20).astype(np.float32)
    flags=np.concatenate([z[key].reshape(len(x),-1) for key in word.MASKS],axis=1).astype(np.float32)
    frames=np.concatenate([values,flags,np.ones((len(x),1),np.float32)],axis=1)
    # Use the selected geometry-only bundle; the GRU models temporal changes.
    # Word ablation does not prove this is optimal for fingerspelling.
    frames[:,228:454]=0;frames[:,465:470]=0
    if frames.shape!=(len(x),471) or not np.isfinite(frames).all():raise ValueError('Invalid variable-length features')
    return frames


def build_model(classes):
    inputs=tf.keras.Input((None,471));x=tf.keras.layers.Masking(0.)(inputs)
    x=tf.keras.layers.Bidirectional(tf.keras.layers.GRU(64,return_sequences=True))(x)
    return tf.keras.Model(inputs,tf.keras.layers.Dense(classes)(x))


def ctc_loss(labels,logits,lengths,target_lengths):
    return tf.nn.ctc_loss(labels,logits,target_lengths,lengths,logits_time_major=False,blank_index=0)


def decode(logits,lengths,mapping):
    decoded,_=tf.nn.ctc_greedy_decoder(tf.transpose(logits,[1,0,2]),tf.convert_to_tensor(lengths,tf.int32),merge_repeated=True,blank_index=0)
    dense=tf.sparse.to_dense(decoded[0],default_value=-1).numpy()
    reverse={i:c for c,i in mapping['characters'].items()};reverse[1]='\ufffd'
    return [''.join(reverse.get(int(i),'\ufffd') for i in row if i>=0) for row in dense]


def batch(sequences,targets,indices):
    lengths=np.asarray([len(sequences[i]) for i in indices],np.int32)
    target_lengths=np.asarray([len(targets[i]) for i in indices],np.int32)
    x=np.zeros((len(indices),int(lengths.max()),471),np.float32)
    y=np.zeros((len(indices),int(target_lengths.max())),np.int32)
    for j,i in enumerate(indices):x[j,:lengths[j]]=sequences[i];y[j,:target_lengths[j]]=targets[i]
    return x,y,lengths,target_lengths


def assess(model,sequences,targets,texts,mapping):
    hypotheses=[];losses=[]
    for start in range(0,len(sequences),8):
        x,y,n,k=batch(sequences,targets,list(range(start,min(start+8,len(sequences)))))
        logits=model(x,training=False)
        losses.extend(ctc_loss(y,logits,n,k).numpy().tolist());hypotheses+=decode(logits,n,mapping)
    metrics=sequence_metrics(texts,hypotheses)
    return dict(**metrics,mean_ctc_loss=float(np.mean(losses))),hypotheses


def budget_time(kind):
    if kind=='cpu':return time.process_time()
    if kind=='wall':return time.monotonic()
    raise ValueError('Budget clock must be wall or cpu')


def train(manifest,readiness,output,do_train=False,epochs=20,seconds=300,budget_clock='wall'):
    if not manifest.resolve().is_relative_to((word.ROOT/'dataset/model_ready/FSBOARD_TASKS_RGB_v1').resolve()):raise ValueError('Fresh RGB/Tasks only')
    ready=json.loads(readiness.read_text());rows=json.loads(manifest.read_text())
    pins=json.loads((readiness.parent/'input_pins.json').read_text())
    if sha(manifest)!=pins['sha256']:raise ValueError('Readiness applies to different manifest')
    if not ready['allow_development_training']:return dict(status='BLOCKED_DATA_READINESS',gates=ready['gates'])
    if not do_train:return dict(status='READY_FOR_SMALL_CTC_DEVELOPMENT_PILOT',gates=ready['gates'])
    if not 1<=epochs<=20 or not 10<=seconds<=300 or budget_clock not in ('wall','cpu'):raise ValueError('Bounded to20 epochs /300seconds; explicit wall/cpu clock')
    if output.exists():raise FileExistsError('Prior experiment preserved')
    archives=[];protected={str(manifest):sha(manifest),str(readiness):sha(readiness),str(word.FROZEN):sha(word.FROZEN)}
    mapping=vocabulary(rows)
    for row in rows:
        if row['status'] not in ('EXTRACTED','REUSED'):raise ValueError('Unusable source')
        path=word.ROOT/row['geometry_path']
        if sha(path)!=row['geometry_sha256']:raise ValueError('Changed geometry source')
        with np.load(path,allow_pickle=False) as f:z={k:f[k] for k in f.files}
        protected[str(path)]=row['geometry_sha256'];archives.append(z)
    scale=word.fit_scale([word.coordinates_and_mask(z) for row,z in zip(rows,archives) if row['split']=='train'])
    splits={}
    for split in ('train','val'):
        indices=[i for i,r in enumerate(rows) if r['split']==split]
        splits[split]=([frame_pack(archives[i],scale) for i in indices],[encode(rows[i]['text'],mapping)[0] for i in indices],
            [rows[i]['text'] for i in indices],[rows[i] for i in indices])
    output.mkdir(parents=True);word.write(output/'tokenizer.json',mapping);word.write(output/'protected_inputs.json',protected)
    with (output/'train_scale.npy').open('xb') as f:np.save(f,scale)
    tf.keras.backend.clear_session();word.set_reproducibility(42);model=build_model(len(mapping['characters'])+2)
    optimizer=tf.keras.optimizers.Adam(.001,clipnorm=1)
    word.write(output/'experiment_config.json',dict(seed=42,max_epochs=epochs,max_seconds=seconds,budget_clock=budget_clock,budget_check='batch boundaries; one TensorFlow batch/compile and final validation can overshoot',batch=8,architecture='Masking -> BiGRU64 per direction -> linear Dense',
        optimizer='Adam .001 clipnorm1',blank_id=0,unknown_id=1,temporal_downsampling='NONE; all native frames',feature_dimension=471,
        scaling='Selected word geometry-only pack; velocity values/flags zero; TRAIN-only RMS, no centering, clamp+-20',selection='minimum VAL CER; VAL CTC loss breaks ties',
        target_normalization='NONE; official exact case, spaces, punctuation, repeats',output='raw logits for tf.nn.ctc_loss',
        scope='Small source-supervised fingerspelling development pilot; not continuous ASL translation, not causal/streaming',
        tensorflow=tf.__version__,keras=tf.keras.__version__,source_sha256=sha(Path(__file__)),gates=ready['gates']))

    @tf.function(input_signature=[tf.TensorSpec((None,None,471),tf.float32),tf.TensorSpec((None,None),tf.int32),tf.TensorSpec((None,),tf.int32),tf.TensorSpec((None,),tf.int32)])
    def step(x,y,n,k):
        with tf.GradientTape() as tape:loss=tf.reduce_mean(ctc_loss(y,model(x,training=True),n,k))
        gradients=tape.gradient(loss,model.trainable_variables)
        tf.debugging.assert_all_finite(loss,'Nonfinite CTC loss')
        for gradient in gradients:tf.debugging.assert_all_finite(gradient,'Nonfinite CTC gradient')
        norm=tf.linalg.global_norm(gradients);optimizer.apply_gradients(zip(gradients,model.trainable_variables));return loss,norm

    rng=np.random.default_rng(42);history=[];best=(float('inf'),float('inf'));started=time.monotonic();cpu_started=time.process_time();budget_started=budget_time(budget_clock)
    for epoch in range(epochs):
        order=rng.permutation(len(splits['train'][0]));losses=[];norms=[]
        for start in range(0,len(order),8):
            values=batch(*splits['train'][:2],order[start:start+8]);loss,norm=step(*values);losses.append(float(loss));norms.append(float(norm))
            if budget_time(budget_clock)-budget_started>=seconds:break
        validation,_=assess(model,*splits['val'][:3],mapping)
        row=dict(epoch=epoch+1,train_ctc_loss=float(np.mean(losses)),val_ctc_loss=validation['mean_ctc_loss'],val_cer=validation['error_rate'],val_exact_match=validation['exact_match'],gradient_norm=float(np.mean(norms)),elapsed_seconds=time.monotonic()-started,
            cpu_seconds=time.process_time()-cpu_started,completed_batches=len(losses),partial_epoch=len(losses)<int(np.ceil(len(order)/8)))
        history.append(row);print(json.dumps(row),flush=True)
        score=(row['val_cer'],row['val_ctc_loss'])
        if score<best:best=score;model.save(output/'best_model.keras')
        if budget_time(budget_clock)-budget_started>=seconds:break
    word.csvwrite(output/'history.csv',history);selected=tf.keras.models.load_model(output/'best_model.keras',compile=False)
    results={};predictions=[]
    for split,(x,y,texts,records) in splits.items():
        results[split],hypotheses=assess(selected,x,y,texts,mapping)
        for record,text,hyp in zip(records,texts,hypotheses):predictions.append(dict(split=split,video_id=record['video_id'],signer_id=record['signer_id'],reference=text,hypothesis=hyp,exact=text==hyp))
    sample=splits['val'][0][0][None];np.testing.assert_allclose(selected(sample,training=False).numpy(),tf.keras.models.load_model(output/'best_model.keras',compile=False)(sample,training=False).numpy(),atol=1e-7)
    if any(sha(Path(path))!=digest for path,digest in protected.items()):raise ValueError('Protected source changed')
    slice_results=[]
    for split in ('train','val'):
        for name,condition in [('J',lambda text:'j' in text.lower()),('Z',lambda text:'z' in text.lower()),
            ('repeated_letters',lambda text:bool(re.search(r'([A-Za-z])\1',text,re.I))),('numeric_strings',lambda text:any(c.isdigit() for c in text))]:
            subset=[r for r in predictions if r['split']==split and condition(r['reference'])]
            slice_results.append(dict(split=split,slice=name,**sequence_metrics([r['reference'] for r in subset],[r['hypothesis'] for r in subset])))
    word.write(output/'sequence_slice_metrics.json',slice_results)
    word.csvwrite(output/'predictions_train_val.csv',predictions);word.write(output/'results.json',dict(metrics=results,epochs=len(history),
        best_epoch=min(history,key=lambda r:(r['val_cer'],r['val_ctc_loss']))['epoch'],protected_hashes_verified=len(protected),
        note='CTC pilot only; greedy decoding without lexicon/sentence templates; no independent >=90% or browser latency claim'))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--readiness',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--train',action='store_true');p.add_argument('--epochs',type=int,default=20);p.add_argument('--seconds',type=int,default=300);p.add_argument('--budget-clock',choices=['wall','cpu'],default='wall')
    a=p.parse_args();print(json.dumps(train(a.manifest,a.readiness,a.output,a.train,a.epochs,a.seconds,a.budget_clock),indent=2))


if __name__=='__main__':main()
