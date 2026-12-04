"""
bilstm_model.py

Defines the character-level BiLSTM architecture for the Document Module
— Safe/Malicious binary classification over extracted document content
(visible text + macro source code + PDF structural keywords + HTML
script content — see document/preprocessing/extractors.py).

Architecture:
    Input(MAX_SEQUENCE_LENGTH)
      -> Embedding(CHAR_VOCAB_SIZE, EMBEDDING_DIM)
      -> SpatialDropout1D
      -> Bidirectional(LSTM(LSTM_UNITS, recurrent_dropout, L2))
      -> Dropout
      -> Dense(DENSE_UNITS, relu, L2)
      -> Dropout
      -> Dense(2, softmax)

Regularization (SpatialDropout1D, recurrent dropout, L2 on both the
LSTM and Dense layers) is included from the start here, applying the
lesson learned from Email's BiLSTM (which needed these added after
observing overfitting) and Website's MLP (needed L2 added after
diagnosing saturated/overconfident predictions) proactively, rather
than waiting to discover the same problem a third time.

use_cudnn=False was carried over from Email's BiLSTM by default, but was
INCORRECT here and has been removed — TWO separate things needed
fixing, not just one:
  1. cuDNN's fused LSTM kernel rejects Bidirectional's reversed mask
     ONLY when a mask actually exists. Email's Embedding layer uses
     mask_zero=True, so that constraint genuinely applies there.
     Document's Embedding layer (below) does NOT use masking, so there
     was never a mask for cuDNN to reject in the first place.
  2. cuDNN's fused kernel also requires recurrent_dropout == 0
     (confirmed via TensorFlow's own documentation — this is
     independent of the masking issue above). Document's config
     originally set RECURRENT_DROPOUT_RATE=0.2, which alone would have
     kept forcing the slow fallback path even after fixing (1).
     RECURRENT_DROPOUT_RATE is now 0.0 in configs/document_config.py.
Both together are confirmed to have caused a roughly 70-minute-per-epoch
slowdown in practice (vs Email's ~5-6 seconds/epoch) — wildly
disproportionate to the 7.5x-longer sequence length alone. Fixing both
restores GPU-accelerated (cuDNN) training.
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

from EMDTS.configs.document_config import (  # noqa: E402
    CHAR_VOCAB_SIZE,
    DENSE_UNITS,
    DROPOUT_RATE,
    EMBEDDING_DIM,
    L2_REG,
    LEARNING_RATE,
    LSTM_UNITS,
    MAX_SEQUENCE_LENGTH,
    RECURRENT_DROPOUT_RATE,
    SPATIAL_DROPOUT_RATE,
)


def build_document_bilstm(
    vocab_size: int = CHAR_VOCAB_SIZE,
    max_sequence_length: int = MAX_SEQUENCE_LENGTH,
    embedding_dim: int = EMBEDDING_DIM,
    lstm_units: int = LSTM_UNITS,
    dense_units: int = DENSE_UNITS,
    dropout_rate: float = DROPOUT_RATE,
    spatial_dropout_rate: float = SPATIAL_DROPOUT_RATE,
    recurrent_dropout_rate: float = RECURRENT_DROPOUT_RATE,
    l2_reg: float = L2_REG,
    learning_rate: float = LEARNING_RATE,
) -> keras.Model:
    """
    Build and compile the Document Module's character-level BiLSTM.

    Returns:
        A compiled tf.keras.Model, sparse categorical cross-entropy
        loss (integer labels, matching Email's convention), 2-class
        softmax output (Safe=0, Malicious=1 — see configs.CLASS_NAMES).
    """
    inputs = keras.Input(shape=(max_sequence_length,), name="document_chars")

    x = layers.Embedding(
        input_dim=vocab_size + 1,  # +1 for the OOV/padding-adjacent index Tokenizer reserves
        output_dim=embedding_dim,
        name="char_embedding",
    )(inputs)
    x = layers.SpatialDropout1D(spatial_dropout_rate, name="spatial_dropout")(x)

    x = layers.Bidirectional(
        layers.LSTM(
            lstm_units,
            recurrent_dropout=recurrent_dropout_rate,
            kernel_regularizer=l2(l2_reg),
        ),
        name="bilstm",
    )(x)
    x = layers.Dropout(dropout_rate, name="dropout_1")(x)

    x = layers.Dense(
        dense_units, activation="relu", kernel_regularizer=l2(l2_reg), name="dense_1"
    )(x)
    x = layers.Dropout(dropout_rate, name="dropout_2")(x)

    outputs = layers.Dense(2, activation="softmax", name="prediction")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="document_char_bilstm")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    model = build_document_bilstm()
    model.summary()
