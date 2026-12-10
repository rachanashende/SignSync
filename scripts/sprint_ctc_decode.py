"""Unconstrained beam decoding. No vocabulary/dictionary or target text input."""
import numpy as np
import tensorflow as tf


def path_summary(logits):
    """Display diagnostics only, NOT a CTC sequence probability or idle decision."""
    values=np.asarray(logits,dtype=np.float64)
    if values.ndim==3 and len(values)==1:values=values[0]
    if values.ndim!=2 or not 1<=len(values)<=3000 or values.shape[1]<3 or not np.isfinite(values).all():
        raise ValueError('Finite nonempty TxClasses logits required')
    shifted=values-values.max(axis=-1,keepdims=True)
    p=np.exp(shifted);p/=p.sum(axis=-1,keepdims=True)
    ids=p.argmax(axis=-1);characters=ids>=2
    confidence=float(p.max(axis=-1)[characters].mean()) if characters.any() else None
    return dict(character_argmax_frames=int(characters.sum()),unknown_argmax_frames=int((ids==1).sum()),
        mean_character_path_posterior=confidence,blank_argmax_fraction=float((ids==0).mean()),
        mean_blank_posterior=float(p[:,0].mean()),entropy_nats=float((-p*np.log(np.maximum(p,1e-12))).sum(axis=-1).mean()),
        calibrated=False,sequence_probability=False,idle_detector=False)


def beam_decode(logits,lengths,mapping,width=10):
    if not 1<=width<=32:raise ValueError('Bounded beam width1..32')
    # TensorFlow beam search uses the LAST class for blank. Original CTC model
    # uses blank0; remap channels, then restore nonblank IDs without touching model.
    reordered=tf.concat([logits[:,:,1:],logits[:,:,:1]],axis=-1)
    decoded,_=tf.nn.ctc_beam_search_decoder(tf.transpose(reordered,[1,0,2]),tf.convert_to_tensor(lengths,tf.int32),beam_width=width,top_paths=1)
    dense=tf.sparse.to_dense(decoded[0],default_value=-1).numpy()
    reverse={i:c for c,i in mapping['characters'].items()};reverse[1]='\ufffd'
    return [''.join(reverse.get(int(i)+1,'\ufffd') for i in row if i>=0) for row in dense]
