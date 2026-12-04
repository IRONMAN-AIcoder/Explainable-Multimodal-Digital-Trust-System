"""
mobilenetv2_model.py

Defines the MobileNetV2-based Screenshot Model — the experimental,
complementary phishing detector operating on website screenshots.

Uses transfer learning: an ImageNet-pretrained MobileNetV2 backbone
(frozen initially) with a custom binary classification head, matching
the two-phase training strategy in
website/training/train_screenshot_model.py:
    Phase 1: train the head only (backbone frozen)
    Phase 2: unfreeze the top backbone layers and fine-tune at a low LR
"""

import os
import sys

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Insert the PARENT of EMDTS/ (not EMDTS/ itself) onto sys.path, and import
# everything as "EMDTS.<pkg>...". This is deliberate: EMDTS/email/ would
# otherwise shadow Python's standard library `email` module the moment
# EMDTS/ is on sys.path, breaking anything (ours or a dependency's) that
# does `import email` for the rest of the process.
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.website_config import (  # noqa: E402
    SCREENSHOT_DROPOUT_RATE,
    SCREENSHOT_FINE_TUNE_AT_LAYER,
    SCREENSHOT_IMAGE_SIZE,
    SCREENSHOT_LEARNING_RATE_FINE_TUNE,
    SCREENSHOT_LEARNING_RATE_HEAD,
)


def build_mobilenetv2(
    input_shape=None,
    dropout_rate: float = None,
    learning_rate: float = None,
) -> keras.Model:
    """
    Build and compile the Screenshot Model with a frozen MobileNetV2
    backbone (ImageNet weights) and a fresh binary classification head.

    Args:
        input_shape: (height, width, channels). Defaults to
            SCREENSHOT_IMAGE_SIZE + (3,).
        dropout_rate: Dropout before the final dense layer. Defaults to
            configs.SCREENSHOT_DROPOUT_RATE.
        learning_rate: Adam learning rate for phase-1 (head-only) training.
            Defaults to configs.SCREENSHOT_LEARNING_RATE_HEAD.

    Returns:
        A compiled tf.keras.Model with the MobileNetV2 backbone frozen
        (backbone.trainable = False), ready for phase-1 training.
    """
    input_shape = input_shape or (*SCREENSHOT_IMAGE_SIZE, 3)
    dropout_rate = (
        dropout_rate if dropout_rate is not None else SCREENSHOT_DROPOUT_RATE
    )
    learning_rate = learning_rate or SCREENSHOT_LEARNING_RATE_HEAD

    backbone = MobileNetV2(
        input_shape=input_shape, include_top=False, weights="imagenet"
    )
    backbone.trainable = False  # phase 1: feature extraction only

    inputs = keras.Input(shape=input_shape, name="screenshot_image")
    # MobileNetV2 expects inputs preprocessed with its own preprocess_input
    # (scales to [-1, 1]); that preprocessing is applied in the data
    # pipeline (see screenshot_data_pipeline.py), not duplicated here.
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="phishing_probability")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="website_screenshot_mobilenetv2")
    model.backbone = backbone  # convenient handle for the fine-tuning phase

    _compile(model, learning_rate)
    return model


def _compile(model: keras.Model, learning_rate: float) -> None:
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


def unfreeze_for_fine_tuning(
    model: keras.Model,
    fine_tune_at_layer: int = None,
    learning_rate: float = None,
) -> keras.Model:
    """
    Unfreeze the top layers of the MobileNetV2 backbone for phase-2
    fine-tuning, keeping earlier (more generic) layers frozen, and
    recompile with a much lower learning rate to avoid destroying the
    pretrained weights.

    Args:
        model: A model previously built with build_mobilenetv2 (must have
            the `.backbone` attribute set).
        fine_tune_at_layer: Layer index from which to unfreeze onward.
            Defaults to configs.SCREENSHOT_FINE_TUNE_AT_LAYER.
        learning_rate: Adam learning rate for fine-tuning. Defaults to
            configs.SCREENSHOT_LEARNING_RATE_FINE_TUNE.

    Returns:
        The same model instance, recompiled for fine-tuning.
    """
    fine_tune_at_layer = (
        fine_tune_at_layer
        if fine_tune_at_layer is not None
        else SCREENSHOT_FINE_TUNE_AT_LAYER
    )
    learning_rate = learning_rate or SCREENSHOT_LEARNING_RATE_FINE_TUNE

    backbone = model.backbone
    backbone.trainable = True
    for layer in backbone.layers[:fine_tune_at_layer]:
        layer.trainable = False

    _compile(model, learning_rate)
    return model


if __name__ == "__main__":
    model = build_mobilenetv2()
    model.summary()
    print(f"\nTrainable params (phase 1, head only): "
          f"{sum(tf.size(w).numpy() for w in model.trainable_weights)}")
