"""Bounded TRAIN/VAL-only word experiments. Default validates; --train fits.

Three predeclared arms: static geometry GRU, geometry+motion GRU, and the same
motion features with a temporal CNN. Frozen shoulder-XY is a read-only control.
New representations are experimental and do not change the integration contract.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from acquire_phase3_samples import sha
from export_integration_samples import resample_slots
from train_gru_baseline import set_reproducibility
from train_asl_citizen_40 import classification_metrics,validate_probabilities,dataset

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'dataset/model_ready/ASL_WORD_GEOM_MOTION_v1/run_20261205_v1'
FROZEN_DATA=ROOT/'dataset/model_ready/ASL_CITIZEN_40_SHOULDER_XY_v1/run_20261115T154728Z_0d38e660'
FROZEN=ROOT/'models/asl_citizen_shoulder_xy/run_20261115T154728Z_0d38e660/best_model.keras'
FROZEN_SHA='ea53c031581b54d71ed8e2cc17e6f122ba62d3b8e905c9fbf3d11a6472bb9efd'
MASKS=['hand_detected','pose_detected','inference_ok','hand_geometry_valid','hand_body_valid',
       'body_reference_valid','hand_scale_valid','hand_geometry_velocity_valid',
       'hand_body_velocity_valid','pose_body_velocity_valid']
BLOCKS=[('hand_geometry_xyz','hand_geometry_valid'),('hand_body_xy','hand_body_valid'),
        ('pose_body_xy','body_reference_valid'),('hand_to_body_scale','hand_scale_valid'),
        ('hand_geometry_velocity','hand_geometry_velocity_valid'),('hand_body_velocity','hand_body_velocity_valid'),
        ('pose_body_velocity','pose_body_velocity_valid')]
ARMS=['geometry_gru','motion_gru','motion_tcn']


def write(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)


def csvwrite(path,rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def coordinates_and_mask(z):
    count=len(z['timestamps_ms']);parts=[];valid=[]
    for name,mask in BLOCKS:
        values=z[name];present=z[mask]
        expanded=present.reshape(present.shape+(1,)*(values.ndim-present.ndim))
        expanded=np.broadcast_to(expanded,values.shape)
        if present.dtype!=np.bool_ or not np.isfinite(values).all() or np.any(values[~expanded]!=0):raise ValueError('Invalid feature mask: '+name)
        parts.append(values.reshape(count,-1));valid.append(expanded.reshape(count,-1))
    x=np.concatenate(parts,axis=1);mask=np.concatenate(valid,axis=1)
    if x.shape!=(count,454) or not np.array_equal(x,z['features']):raise ValueError('Named/flat feature order mismatch')
    return x,mask


def fit_scale(sequences):
    """TRAIN-only valid-channel RMS; missing entries never become nonzero."""
    square=np.zeros(454,np.float64);counts=np.zeros(454,np.int64)
    for x,mask in sequences:
        square+=np.sum(np.where(mask,x.astype(np.float64)**2,0),axis=0);counts+=mask.sum(axis=0)
    return np.maximum(np.sqrt(square/np.maximum(counts,1)),1e-3).astype(np.float32)


def pack(z,scale,static=False):
    x,valid=coordinates_and_mask(z)
    values=np.clip(np.where(valid,x/scale,0),-20,20).astype(np.float32)
    flags=np.concatenate([z[key].reshape(len(x),-1) for key in MASKS],axis=1).astype(np.float32)
    if flags.shape!=(len(x),16):raise ValueError('Unexpected mask ordering')
    frames=np.concatenate([values,flags,np.ones((len(x),1),np.float32)],axis=1)
    if static:frames[:,228:454]=0;frames[:,465:470]=0
    slots=resample_slots(z['timestamps_ms']);result=np.zeros((60,471),np.float32)
    real=slots>=0;result[real]=frames[slots[real]]
    if not np.isfinite(result).all():raise ValueError('Nonfinite packed input')
    return result


def load_inputs():
    rows=json.loads((DATA/'manifest.json').read_text());labels=json.loads((DATA/'labels.json').read_text())
    names=labels['index_to_class'];mapping=labels['class_to_index']
    if len(names)!=40 or mapping!={name:i for i,name in enumerate(names)}:raise ValueError('Label order mismatch')
    if Counter(r['split'] for r in rows)!={'train':578,'val':154}:raise ValueError('Unexpected TRAIN/VAL counts')
    if len({r['source_video_id'] for r in rows})!=732:raise ValueError('Duplicate source ID')
    if {r['signer_id'] for r in rows if r['split']=='train'}&{r['signer_id'] for r in rows if r['split']=='val'}:raise ValueError('Signer leakage')
    sequences=[];pins={str(DATA/'manifest.json'):sha(DATA/'manifest.json'),str(DATA/'labels.json'):sha(DATA/'labels.json')}
    for row in rows:
        path=ROOT/row['feature_path']
        if sha(path)!=row['feature_sha256']:raise ValueError('Prepared features changed')
        with np.load(path,allow_pickle=False) as f:z={k:f[k] for k in f.files}
        for key,value in [('split',row['split']),('signer_id',row['signer_id']),('label',row['label']),('video_id',row['source_video_id'])]:
            if z[key].item()!=value:raise ValueError('Source alignment mismatch')
        if int(z['label_index'])!=mapping[row['label']]:raise ValueError('Label index mismatch')
        sequences.append(z);pins[str(path)]=row['feature_sha256']
    scale=fit_scale([coordinates_and_mask(z) for row,z in zip(rows,sequences) if row['split']=='train'])
    arrays={}
    for split in ('train','val'):
        selected=sorted([(r,z) for r,z in zip(rows,sequences) if r['split']==split],key=lambda p:int(p[0]['index_in_split']))
        records=[r for r,z in selected]
        if [int(r['index_in_split']) for r in records]!=list(range(len(records))):raise ValueError('Noncontiguous source order')
        arrays[split]=(np.stack([pack(z,scale) for r,z in selected]),np.asarray([int(r['label_index']) for r in records],np.int64),records)
    if sha(FROZEN)!=FROZEN_SHA:raise ValueError('Frozen model changed')
    pins[str(FROZEN)]=FROZEN_SHA
    return arrays,labels,scale,pins


def build_model(architecture):
    inputs=tf.keras.Input((60,471));regularizer=tf.keras.regularizers.l2(1e-4)
    if architecture=='gru':x=tf.keras.layers.GRU(64,kernel_regularizer=regularizer)(tf.keras.layers.Masking(0.)(inputs))
    elif architecture=='tcn':
        x=inputs;mask=inputs[:,:,-1:]
        for dilation in (1,2,4,8):
            x=tf.keras.layers.Conv1D(64,3,padding='same',dilation_rate=dilation,activation='relu',kernel_regularizer=regularizer)(x)
            x=tf.keras.layers.Multiply()([x,mask])
        x=tf.keras.layers.GlobalAveragePooling1D()(x,mask=tf.keras.ops.cast(inputs[:,:,-1],'bool'))
    else:raise ValueError('Unknown architecture')
    outputs=tf.keras.layers.Dense(40,activation='softmax')(x)
    model=tf.keras.Model(inputs,outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(.001,clipnorm=1),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    return model


def probabilities(model,x):
    p=np.concatenate([model(x[i:i+64],training=False).numpy() for i in range(0,len(x),64)])
    validate_probabilities(p,len(x));return p


def evaluate(model,arrays,names,output):
    results={};predictions=[];classes=[];groups=[]
    for split,(x,y,records) in arrays.items():
        p=probabilities(model,x);pred=p.argmax(1);metrics,perclass,confusion=classification_metrics(y,pred,names)
        results[split]={**metrics,'minimum_class_recall':min(r['recall'] for r in perclass),'classes_zero_recall':sum(r['recall']==0 for r in perclass)}
        classes.extend(dict(split=split,**r) for r in perclass)
        np.savetxt(output/f'confusion_{split}.csv',confusion,delimiter=',',fmt='%d')
        for i,row in enumerate(records):predictions.append(dict(split=split,video_id=row['source_video_id'],signer_id=row['signer_id'],true_label=row['label'],predicted=names[pred[i]],confidence=float(p[i].max()),correct=bool(pred[i]==y[i]),quality_flagged=bool(row['quality_flags']),hand_geometry_rate=row['hand_geometry_rate']))
        strata=[('quality',str(flag),[i for i,r in enumerate(records) if bool(r['quality_flags'])==flag]) for flag in (False,True)]
        strata += [('signer',signer,[i for i,r in enumerate(records) if r['signer_id']==signer]) for signer in sorted({r['signer_id'] for r in records})]
        for kind,value,indices in strata:
            if indices:
                group,_,_=classification_metrics(y[indices],pred[indices],names)
                groups.append(dict(split=split,kind=kind,value=value,**group))
    csvwrite(output/'predictions_train_val.csv',predictions);csvwrite(output/'per_class.csv',classes);csvwrite(output/'quality_signer_groups.csv',groups)
    forward=tf.function(lambda a:model(a,training=False));sample=arrays['val'][0][:1]
    for _ in range(5):forward(sample).numpy()
    costs=[]
    for _ in range(30):
        start=time.perf_counter();forward(sample).numpy();costs.append((time.perf_counter()-start)*1000)
    results['inference_cost']=dict(p50_ms=float(np.median(costs)),p95_ms=float(np.quantile(costs,.95)),batch=1,repeats=30,scope='Python CPU model forward only; excludes tracking/window capture/browser; concurrent acquisition may contend')
    write(output/'metrics.json',results);return results


class TimeBudget(tf.keras.callbacks.Callback):
    def __init__(self,seconds):super().__init__();self.seconds=seconds
    def on_train_begin(self,logs=None):self.started=time.monotonic()
    def on_epoch_end(self,epoch,logs=None):
        if time.monotonic()-self.started>=self.seconds:self.model.stop_training=True


def run(output,train=False,epochs=100,seconds=900):
    arrays,labels,scale,pins=load_inputs()
    if not train:return dict(mode='VALIDATED',shapes={s:list(v[0].shape) for s,v in arrays.items()},test_access=False)
    if not 1<=epochs<=100 or not 10<=seconds<=900:raise ValueError('Budget: <=100 epochs and <=900 seconds per arm')
    if output.exists():raise FileExistsError('Existing experiment preserved')
    output.mkdir(parents=True);write(output/'protected_inputs.json',pins)
    write(output/'experiment_config.json',dict(seed=42,arms=ARMS,epochs=epochs,max_seconds_per_arm=seconds,optimizer='Adam .001 clipnorm1',
        batch=32,gru_units=64,dropout=0,l2=.0001,early_stopping_patience=35,scheduler_patience=10,checkpoint='minimum VAL loss',
        feature_dimension=471,coordinate_blocks=BLOCKS,mask_order=MASKS,scaling='TRAIN-only valid-channel RMS floor1e-3, clamp+-20; no centering',
        temporal='exact existing resample_slots; nearest timestamp60 or original frames+right pad; original velocities computed BEFORE resampling',
        selection='VAL macro-F1 primary, accuracy secondary, minimum recall then inference cost; no TEST',
        differences_from_frozen='geometry/missingness/RMS bundle and input dimension; no attribution to one component versus frozen',
        tensorflow=tf.__version__,keras=tf.keras.__version__,source_sha256=sha(Path(__file__))))
    with (output/'train_only_scale.npy').open('xb') as f:np.save(f,scale)
    write(output/'labels.json',labels)
    baseline_arrays={}
    for split,(x,y,records) in arrays.items():
        oldx=np.load(FROZEN_DATA/f'X_{split}.npy',allow_pickle=False);oldy=np.load(FROZEN_DATA/f'y_{split}.npy',allow_pickle=False)
        np.testing.assert_array_equal(oldy,y)
        if oldx.shape!=(len(y),60,149) or oldx.dtype!=np.float32 or not np.isfinite(oldx).all():raise ValueError('Frozen TRAIN/VAL interface mismatch')
        baseline_arrays[split]=(oldx,oldy,records)
        pins[str(FROZEN_DATA/f'X_{split}.npy')]=sha(FROZEN_DATA/f'X_{split}.npy')
        pins[str(FROZEN_DATA/f'y_{split}.npy')]=sha(FROZEN_DATA/f'y_{split}.npy')
    reference=output/'frozen_reference';reference.mkdir()
    write(output/'allowed_input_hashes.json',pins)
    frozen=tf.keras.models.load_model(FROZEN,compile=False)
    summary={'frozen_reference':evaluate(frozen,baseline_arrays,labels['index_to_class'],reference)};del frozen
    initial_hashes={}
    for arm in ARMS:
        folder=output/arm;folder.mkdir();tf.keras.backend.clear_session();set_reproducibility(42)
        current={s:(x.copy(),y,r) for s,(x,y,r) in arrays.items()}
        if arm=='geometry_gru':
            for x,y,r in current.values():x[:,:,228:454]=0;x[:,:,465:470]=0
        model=build_model('tcn' if arm.endswith('tcn') else 'gru')
        import hashlib
        initial_hashes[arm]=hashlib.sha256(b''.join(w.tobytes() for w in model.get_weights())).hexdigest()
        if arm=='motion_gru' and initial_hashes[arm]!=initial_hashes['geometry_gru']:raise ValueError('Matched GRU initialization failed')
        checkpoint=folder/'best_model.keras';budget=TimeBudget(seconds)
        callbacks=[tf.keras.callbacks.ModelCheckpoint(str(checkpoint),monitor='val_loss',mode='min',save_best_only=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=10,min_delta=.0001,min_lr=1e-5),
            tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=35,min_delta=.0001),tf.keras.callbacks.TerminateOnNaN(),budget]
        print('TRAINING_ARM',arm,flush=True)
        started=time.monotonic()
        history=model.fit(dataset(*current['train'][:2],True,42),validation_data=dataset(*current['val'][:2],False,42),epochs=epochs,callbacks=callbacks,verbose=2).history
        csvwrite(folder/'history.csv',[dict(epoch=i+1,**{k:float(v[i]) for k,v in history.items()}) for i in range(len(history['loss']))])
        selected=tf.keras.models.load_model(checkpoint,compile=False);reload=tf.keras.models.load_model(checkpoint,compile=False)
        np.testing.assert_allclose(probabilities(selected,current['val'][0][:2]),probabilities(reload,current['val'][0][:2]),atol=1e-7)
        result=evaluate(selected,current,labels['index_to_class'],folder)
        result.update(best_epoch=int(np.argmin(history['val_loss']))+1,epochs=len(history['loss']),parameters=model.count_params(),training_seconds=time.monotonic()-started,
            initial_weights_sha256=initial_hashes[arm],model_sha256=sha(checkpoint),checkpoint=str(checkpoint))
        write(folder/'run_result.json',result);summary[arm]=result
    reference=summary['frozen_reference']['val'];eligible=[a for a in ARMS if summary[a]['val']['macro_f1']>=reference['macro_f1'] and summary[a]['val']['accuracy']>=reference['accuracy']]
    winner=max(eligible,key=lambda a:(summary[a]['val']['macro_f1'],summary[a]['val']['accuracy'],summary[a]['val']['minimum_class_recall'],-summary[a]['inference_cost']['p95_ms'])) if eligible else 'frozen_reference'
    changed=[path for path,digest in pins.items() if sha(Path(path))!=digest]
    if changed:raise ValueError('Protected data changed: '+str(changed))
    write(output/'comparison.json',dict(results=summary,selected_for_further_validation=winner,protected_hashes_verified=len(pins),test_access=False,
        warning='Repeated use of only five VAL signers risks validation overfitting; no independently verified >=90% claim or production promotion'))
    return dict(selected=winner,results={a:r['val'] for a,r in summary.items()},protected_hashes_verified=len(pins))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--train',action='store_true');p.add_argument('--epochs',type=int,default=100);p.add_argument('--seconds-per-arm',type=int,default=900)
    a=p.parse_args();print(json.dumps(run(a.output,a.train,a.epochs,a.seconds_per_arm),indent=2))


if __name__=='__main__':main()
