"""Pinned development-only native-frame CTC inference. Never accepted captions.

The model fails recognition gates, is bidirectional/noncausal, and has no trained
idle class. Greedy candidates are debugging output, not automatic transcription.
"""
import json
from pathlib import Path
import numpy as np
import phase4_word_ablation as word
import train_fsboard_ctc_pilot as ctc
from sprint_ctc_decode import path_summary

DEFAULT=word.ROOT/'results/evaluation/accuracy_sprint/run_20261206_v1/ctc_fast/runtime_candidate.json'


def load(config_path=DEFAULT):
    config=json.loads(config_path.read_text())
    for path,digest in config['pins'].items():
        if word.sha(Path(path))!=digest:raise ValueError('CTC artifact/source changed: '+path)
    stride=config.get('output_stride',1)
    if type(stride) is not int or stride not in (1,2):raise ValueError('Unsupported CTC temporal output stride')
    custom={}
    if stride==2:
        from ctc_stride2_layers import Stride2Mask
        custom={'ASLResearch>Stride2Mask':Stride2Mask}
    model=word.tf.keras.models.load_model(config['model'],compile=False,custom_objects=custom)
    tokenizer=json.loads(Path(config['tokenizer']).read_text());scale=np.load(config['scale'],allow_pickle=False)
    if tokenizer['blank_id']!=0 or tokenizer['unknown_id']!=1 or set(tokenizer['characters'].values())!=set(range(2,44)):
        raise ValueError('Incompatible CTC token IDs')
    if model.input_shape!=(None,None,471) or model.output_shape!=(None,None,44):raise ValueError('CTC model shape mismatch')
    if scale.shape!=(454,) or scale.dtype!=np.float32 or not np.isfinite(scale).all() or not np.all(scale>0):raise ValueError('Invalid CTC TRAIN scale')
    @word.tf.function(input_signature=[word.tf.TensorSpec((None,None,471),word.tf.float32)])
    def forward(x):return model(x,training=False)
    # Compile once before opening camera. Synthetic failed-frame warmup is NOT
    # a recording, training example or recognition result; model is non-stateful.
    warm=np.zeros((1,8,471),np.float32);warm[:,:,-1]=1
    forward(warm).numpy()
    return forward,tokenizer,scale,config


def predict(segment,assets,width,height):
    from test_asl_webcam import LandmarkBuffer
    from validate_geometry_webcam import convert_buffer
    from asl_recording_safety import readiness
    import time
    forward,tokenizer,scale,config=assets;buffer=LandmarkBuffer(240,7)
    for timestamp,(packed,ok) in segment['frames']:buffer.append(timestamp,packed,ok)
    event=dict(stream='fingerspelling',segment_id=segment['segment_id'],accepted=False,text='',
        start_ms=segment['start_ms'],end_ms=segment['end_ms'],boundary_status=segment['boundary_status'],
        status='EXPERIMENTAL_CTC_NOT_RELEASE_ELIGIBLE',calibrated=False,sequence_probability=False)
    reason=readiness(buffer)
    if reason:return dict(event,reason=reason)
    started=time.perf_counter();_,geo=convert_buffer(buffer,width,height,scale)
    x=ctc.frame_pack(geo,scale)[None]
    logits=forward(x).numpy()
    stride=config.get('output_stride',1)
    if type(stride) is not int or stride not in (1,2):raise ValueError('Unsupported CTC temporal output stride')
    steps=(x.shape[1]+stride-1)//stride
    if logits.shape!=(1,steps,44) or not np.isfinite(logits).all():raise ValueError('Invalid CTC logits')
    decoded=ctc.decode(logits,[steps],tokenizer)[0]
    metrics=path_summary(logits)
    return dict(event,predicted_label=decoded,raw_greedy_text=decoded,path_diagnostics=metrics,
        compute_ms=(time.perf_counter()-started)*1000,frames=x.shape[1],output_steps=steps,output_stride=stride,
        limitation='Weak source-validation recognition; blank is not idle. Explicit experimental mode; no automatic routing or accepted captions.')
