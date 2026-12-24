"""The four thesis networks plus one ablation (hybrid without attention)."""
import tensorflow as tf
from tensorflow.keras import layers as K, Model

class Attention(K.Layer):
    def build(self, s):
        self.W = self.add_weight(name="w", shape=(s[-1], 1))
        self.b = self.add_weight(name="b", shape=(s[1], 1), initializer="zeros")
    def call(self, x):
        a = tf.nn.softmax(tf.nn.tanh(tf.matmul(x, self.W) + self.b), axis=1)
        return tf.reduce_sum(x * a, axis=1), a[..., 0]

def build(kind, L=24, F=4, seed=0):
    tf.keras.utils.set_random_seed(seed)
    i = K.Input((L, F)); x = i; att = None
    if kind == "ANN":
        x = K.Flatten()(x)
        for n in (128, 64, 32): x = K.Dropout(.3)(K.Dense(n, "relu")(x))
    elif kind == "CNN":
        x = K.Conv1D(64, 3, padding="same", activation="relu")(x)
        x = K.MaxPooling1D(2)(K.Conv1D(32, 3, padding="same", activation="relu")(x))
        x = K.Dropout(.3)(K.Dense(32, "relu")(K.Flatten()(x)))
    elif kind == "LSTM":
        x = K.Dropout(.3)(K.LSTM(64, return_sequences=True)(x))
        x = K.Dropout(.3)(K.LSTM(32)(x)); x = K.Dense(32, "relu")(x)
    else:
        x = K.Conv1D(64, 3, padding="same", activation="relu")(x)
        x = K.MaxPooling1D(2)(K.Conv1D(32, 3, padding="same", activation="relu")(x))
        if kind == "CNN-LSTM":
            x = K.Dropout(.3)(K.LSTM(64)(x))
        else:
            x = K.Dropout(.3)(K.LSTM(64, return_sequences=True)(x)); x, att = Attention()(x)
        x = K.Dropout(.3)(K.Dense(32, "relu")(x))
    o = K.Dense(1, "sigmoid", dtype="float32")(x)
    m = Model(i, o); m.compile(tf.keras.optimizers.Adam(1e-3), "binary_crossentropy")
    return m, (Model(i, att) if att is not None else None)
