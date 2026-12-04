"""
conv1d_model.py

Defines the Voice Module's Conv1D architecture — an EXACT reproduction
of the already-validated prototype from prototype_training.ipynb. Per
spec ("the baseline should remain unchanged"), this is not a redesign;
every layer, filter count, kernel size, dropout rate, and L2 strength
below matches the notebook precisely.

Architecture:
    Input(126, 26)
    -> Conv1D(64, k=3) -> BatchNorm -> MaxPool(2) -> Dropout(0.20)
    -> Conv1D(128, k=3) -> BatchNorm -> MaxPool(2) -> Dropout(0.25)
    -> Conv1D(128, k=3) -> BatchNorm -> MaxPool(2) -> Dropout(0.30)
    -> GlobalAveragePooling1D
    -> Dense(128, relu) -> Dropout(0.40)
    -> Dense(1, sigmoid)
"""

import os
import sys

from tensorflow import keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv1D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    Input,
    MaxPooling1D,
)
from tensorflow.keras.regularizers import l2

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.voice_config import (  # noqa: E402
    LEARNING_RATE,
    NUMBER_OF_FEATURES,
    TIME_STEPS,
)

L2_REG = 0.001  


def build_conv1d(
    time_steps: int = TIME_STEPS,
    number_of_features: int = NUMBER_OF_FEATURES,
    learning_rate: float = LEARNING_RATE,
) -> keras.Model:
    """
    Build and compile the Voice Conv1D classifier — identical
    architecture to the validated prototype.

    Args:
        time_steps: Fixed input time dimension (126, per the prototype's
            feature extraction settings).
        number_of_features: Fixed feature dimension (26 = 13 MFCC +
            12 Chroma + 1 ZCR).
        learning_rate: Adam optimizer learning rate (0.001 in the
            original notebook).

    Returns:
        A compiled tf.keras.Model with sigmoid output and binary
        cross-entropy loss, matching the original exactly.
    """
    model = Sequential([
        Input(shape=(time_steps, number_of_features)),

        Conv1D(filters=64, kernel_size=3, activation="relu", padding="same",
               kernel_regularizer=l2(L2_REG)),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.20),

        Conv1D(filters=128, kernel_size=3, activation="relu", padding="same",
               kernel_regularizer=l2(L2_REG)),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.25),

        Conv1D(filters=128, kernel_size=3, activation="relu", padding="same",
               kernel_regularizer=l2(L2_REG)),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.30),

        GlobalAveragePooling1D(),
        Dense(units=128, activation="relu", kernel_regularizer=l2(L2_REG)),
        Dropout(0.40),
        Dense(units=1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    model = build_conv1d()
    model.summary()
