

import os
import sys

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.regularizers import l2

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.email_config import (  
    CLASS_NAMES,
    DENSE_UNITS,
    DROPOUT_RATE,
    EMBEDDING_DIM,
    L2_REG,
    LEARNING_RATE,
    LSTM_UNITS,
    MAX_SEQUENCE_LENGTH,
    RECURRENT_DROPOUT_RATE,
    SPATIAL_DROPOUT_RATE,
    VOCAB_SIZE,
)


def build_bilstm(
    vocab_size: int = VOCAB_SIZE,
    max_sequence_length: int = MAX_SEQUENCE_LENGTH,
    embedding_dim: int = EMBEDDING_DIM,
    lstm_units: int = LSTM_UNITS,
    dense_units: int = DENSE_UNITS,
    dropout_rate: float = DROPOUT_RATE,
    spatial_dropout_rate: float = SPATIAL_DROPOUT_RATE,
    recurrent_dropout_rate: float = RECURRENT_DROPOUT_RATE,
    l2_reg: float = L2_REG,
    num_classes: int = len(CLASS_NAMES),
    learning_rate: float = LEARNING_RATE,
) -> keras.Model:
   
    inputs = keras.Input(shape=(max_sequence_length,), name="email_tokens")

    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        mask_zero=True, 
        name="embedding",
    )(inputs)
    x = layers.SpatialDropout1D(spatial_dropout_rate, name="spatial_dropout")(x)

    x = layers.Bidirectional(
        layers.LSTM(
            lstm_units,
            recurrent_dropout=recurrent_dropout_rate,
            use_cudnn=False,
            name="lstm",
        ),
        name="bidirectional_lstm",
    )(x)
    x = layers.Dropout(dropout_rate, name="dropout_1")(x)

    x = layers.Dense(
        dense_units, activation="relu", kernel_regularizer=l2(l2_reg), name="dense"
    )(x)
    x = layers.Dropout(dropout_rate, name="dropout_2")(x)

    outputs = layers.Dense(
        num_classes, activation="softmax", kernel_regularizer=l2(l2_reg),
        name="class_probabilities",
    )(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="email_bilstm")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    model = build_bilstm()
    model.summary()
