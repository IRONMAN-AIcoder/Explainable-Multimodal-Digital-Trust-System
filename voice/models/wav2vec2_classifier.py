"""
wav2vec2_classifier.py

The small, newly-trained classifier head for the Wav2Vec2-based
supplementary Voice model. Takes the 1536-dim pooled Wav2Vec2 embedding
(mean+std over time, see wav2vec2_feature_extractor.py) as input — the
frozen backbone itself is not part of this Keras model at all, since it
runs separately in PyTorch (see that module for why).

This is deliberately simple: the heavy lifting (learning general speech
structure) was already done by the frozen pretrained backbone, so this
head only needs to learn the much narrower real-vs-fake decision boundary
on top of already-rich features — a large classifier here would just
reintroduce the overfitting risk the Wav2Vec2 features are meant to help
avoid.
"""

import os
import sys

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.regularizers import l2

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.voice_config import (  # noqa: E402
    WAV2VEC2_DENSE_UNITS,
    WAV2VEC2_DROPOUT_RATE,
    WAV2VEC2_L2_REG,
    WAV2VEC2_LEARNING_RATE,
    WAV2VEC2_POOLED_DIM,
)


def build_wav2vec2_classifier(
    input_dim: int = WAV2VEC2_POOLED_DIM,
    dense_units: int = WAV2VEC2_DENSE_UNITS,
    dropout_rate: float = WAV2VEC2_DROPOUT_RATE,
    l2_reg: float = WAV2VEC2_L2_REG,
    learning_rate: float = WAV2VEC2_LEARNING_RATE,
) -> keras.Model:
    """
    Build and compile the small classifier head.

    Architecture: Input(1536) -> Dense(128, relu, L2) -> Dropout
                  -> Dense(32, relu, L2) -> Dropout -> Dense(1, sigmoid)

    Args:
        input_dim: Pooled embedding dimensionality (1536 = 768*2 for
            wav2vec2-base's mean+std pooling).
        dense_units: Units in the first dense layer (second layer uses
            dense_units // 4).
        dropout_rate: Dropout after each dense layer.
        l2_reg: L2 weight regularization strength.
        learning_rate: Adam optimizer learning rate.

    Returns:
        A compiled tf.keras.Model, binary cross-entropy loss, sigmoid
        output — same output convention as the original Conv1D model
        (0=Real, 1=Fake) for drop-in compatibility with the same
        structured-output / inference conventions used elsewhere.
    """
    model = keras.Sequential([
        keras.Input(shape=(input_dim,)),
        layers.Dense(dense_units, activation="relu", kernel_regularizer=l2(l2_reg)),
        layers.Dropout(dropout_rate),
        layers.Dense(dense_units // 4, activation="relu", kernel_regularizer=l2(l2_reg)),
        layers.Dropout(dropout_rate),
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    model = build_wav2vec2_classifier()
    model.summary()
