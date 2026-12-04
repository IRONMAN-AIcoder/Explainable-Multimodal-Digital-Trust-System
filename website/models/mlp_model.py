"""
mlp_model.py

Defines the Multi-Layer Perceptron (MLP) architecture for the Website URL
Feature Model — the primary phishing detector, operating on the canonical
17-dimensional feature vector (see configs/website_config.py).

Architecture (binary classification, sigmoid output):
    Input(17)
      -> Dense(64, relu, L2) -> Dropout
      -> Dense(32, relu, L2) -> Dropout
      -> Dense(16, relu, L2) -> Dropout
      -> Dense(1, sigmoid)

Hidden layer sizes, dropout rate, L2 strength, and learning rate are all
configurable via configs/website_config.py rather than hardcoded here.

L2 regularization was added after diagnosing real-world false positives
(legitimate URLs like a university subdomain and a long JWT-bearing
verification link both scored phishing_probability = 1.0). Feature
ablation on those cases showed the prediction was essentially unmovable
by resetting any single feature to its training-mean value — a signature
of a saturated sigmoid output from unconstrained, large-magnitude
weights, not a genuinely well-calibrated decision driven by identifiable
evidence. L2 directly constrains weight magnitude growth during
training, which targets this failure mode regardless of what dataset the
model is trained on — complementary to (not a replacement for) also
training on a more diverse dataset.
"""

import os
import sys
from typing import List

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.regularizers import l2

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Insert the PARENT of EMDTS/ (not EMDTS/ itself) onto sys.path, and import
# everything as "EMDTS.<pkg>...". This is deliberate: EMDTS/email/ would
# otherwise shadow Python's standard library `email` module the moment
# EMDTS/ is on sys.path, breaking anything (ours or a dependency's) that
# does `import email` for the rest of the process.
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.website_config import ( 
    MLP_DROPOUT_RATE,
    MLP_HIDDEN_UNITS,
    MLP_L2_REG,
    MLP_LEARNING_RATE,
)


def build_mlp(
    input_dim: int,
    hidden_units: List[int] = None,
    dropout_rate: float = None,
    l2_reg: float = None,
    learning_rate: float = None,
) -> keras.Model:
    """
    Build and compile the Website URL Feature MLP.

    Args:
        input_dim: Number of input features (must equal len(FEATURE_COLUMNS)).
        hidden_units: List of hidden layer sizes. Defaults to
            configs.MLP_HIDDEN_UNITS.
        dropout_rate: Dropout rate applied after each hidden layer. Defaults
            to configs.MLP_DROPOUT_RATE.
        l2_reg: L2 weight regularization strength applied to every Dense
            layer's kernel. Defaults to configs.MLP_L2_REG.
        learning_rate: Adam optimizer learning rate. Defaults to
            configs.MLP_LEARNING_RATE.

    Returns:
        A compiled tf.keras.Model ready for training, with binary
        cross-entropy loss and accuracy/AUC metrics.
    """
    hidden_units = hidden_units or MLP_HIDDEN_UNITS
    dropout_rate = dropout_rate if dropout_rate is not None else MLP_DROPOUT_RATE
    l2_reg = l2_reg if l2_reg is not None else MLP_L2_REG
    learning_rate = learning_rate or MLP_LEARNING_RATE

    inputs = keras.Input(shape=(input_dim,), name="url_features")
    x = inputs
    for i, units in enumerate(hidden_units):
        x = layers.Dense(
            units, activation="relu", kernel_regularizer=l2(l2_reg), name=f"dense_{i + 1}"
        )(x)
        x = layers.Dropout(dropout_rate, name=f"dropout_{i + 1}")(x)

    outputs = layers.Dense(
        1, activation="sigmoid", kernel_regularizer=l2(l2_reg), name="phishing_probability"
    )(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="website_url_mlp")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    return model


if __name__ == "__main__":
    # Quick structural smoke test.
    model = build_mlp(input_dim=17)
    model.summary()
