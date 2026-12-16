"""Custom Keras layers of the CNN, needed to load the saved model:

    import tensorflow as tf
    from custom_layers import CUSTOM_OBJECTS
    model = tf.keras.models.load_model("model/best_falling_model.h5", compile=False,
                                       custom_objects=CUSTOM_OBJECTS)
"""
import tensorflow as tf
from tensorflow.keras import layers


class DeltaQ(layers.Layer):
    def call(self, x):
        return tf.concat([tf.zeros_like(x[:, :1, :]), x[:, 1:, :] - x[:, :-1, :]], axis=1)

    def get_config(self):
        return super().get_config()


class CumMeanQ(layers.Layer):
    def call(self, x):
        cs = tf.math.cumsum(x, axis=1)
        seq_len = x.shape[1]
        denom = tf.cast(tf.range(1, seq_len + 1), x.dtype)[None, :, None]
        return cs / denom

    def get_config(self):
        return super().get_config()


class FiLM(layers.Layer):
    def __init__(self, channels, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.gamma_dense = layers.Dense(channels)
        self.beta_dense = layers.Dense(channels)

    def call(self, x, h):
        gamma = tf.reshape(self.gamma_dense(h), (-1, 1, 1, x.shape[-1]))
        beta  = tf.reshape(self.beta_dense(h),  (-1, 1, 1, x.shape[-1]))
        gamma = tf.cast(gamma, x.dtype)
        beta = tf.cast(beta, x.dtype)
        return x * gamma + beta

    def get_config(self):
        config = super().get_config()
        config.update({"channels": self.channels})
        return config


CUSTOM_OBJECTS = {"DeltaQ": DeltaQ, "CumMeanQ": CumMeanQ, "FiLM": FiLM}
