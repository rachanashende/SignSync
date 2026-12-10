"""Safe inference-only custom layer registration; no device/thread configuration."""
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package='ASLResearch')
class Stride2Mask(tf.keras.layers.Layer):
    def call(self,inputs):
        native,convolved=inputs
        lengths=tf.reduce_sum(tf.cast(native[:,:,470]>.5,tf.int32),axis=1)
        return tf.sequence_mask((lengths+1)//2,maxlen=tf.shape(convolved)[1])
