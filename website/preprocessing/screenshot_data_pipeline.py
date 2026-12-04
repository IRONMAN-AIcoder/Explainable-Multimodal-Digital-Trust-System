"""
screenshot_data_pipeline.py

Loads the Website Screenshot Dataset from the fixed directory layout
(image/{train,val,test}/<class_name>/*.jpg) into tf.data.Dataset pipelines,
applying MobileNetV2's required preprocessing.

This module is training/evaluation-time only. Runtime inference on a
single freshly-captured screenshot is handled by
website/inference/screenshot_inference.py, which reuses
`load_and_preprocess_single_image` below to guarantee identical
preprocessing between training and inference.
"""

import os
import sys

import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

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
    SCREENSHOT_BATCH_SIZE,
    SCREENSHOT_IMAGE_SIZE,
    SCREENSHOT_TEST_DIR,
    SCREENSHOT_TRAIN_DIR,
    SCREENSHOT_VAL_DIR,
)


def _check_dir(path: str, split_name: str) -> None:
    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"Screenshot {split_name} directory not found at {path}. "
            f"Expected one subfolder per class (e.g. 'legitimate/', "
            f"'phishing/') containing images. Check "
            f"configs/website_config.py SCREENSHOT_* paths and your "
            f"EMDTS_DATASET_ROOT setting."
        )


def load_screenshot_datasets():
    """
    Load train/val/test screenshot datasets as tf.data.Dataset pipelines,
    with images resized to SCREENSHOT_IMAGE_SIZE and preprocessed with
    MobileNetV2's preprocess_input (scales pixels to [-1, 1]).

    Returns:
        (train_ds, val_ds, test_ds, class_names) — class_names is the
        list of class folder names in label-index order (index 0, 1, ...),
        as inferred by Keras from the train directory.

    Raises:
        FileNotFoundError: if any split directory is missing.
    """
    _check_dir(SCREENSHOT_TRAIN_DIR, "train")
    _check_dir(SCREENSHOT_VAL_DIR, "val")
    _check_dir(SCREENSHOT_TEST_DIR, "test")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        SCREENSHOT_TRAIN_DIR,
        image_size=SCREENSHOT_IMAGE_SIZE,
        batch_size=SCREENSHOT_BATCH_SIZE,
        label_mode="binary",
        shuffle=True,
        seed=42,
    )
    class_names = train_ds.class_names

    val_ds = tf.keras.utils.image_dataset_from_directory(
        SCREENSHOT_VAL_DIR,
        image_size=SCREENSHOT_IMAGE_SIZE,
        batch_size=SCREENSHOT_BATCH_SIZE,
        label_mode="binary",
        shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        SCREENSHOT_TEST_DIR,
        image_size=SCREENSHOT_IMAGE_SIZE,
        batch_size=SCREENSHOT_BATCH_SIZE,
        label_mode="binary",
        shuffle=False,
    )

    def _preprocess(images, labels):
        return preprocess_input(images), labels

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(_preprocess, num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_ds.map(_preprocess, num_parallel_calls=autotune).prefetch(autotune)
    test_ds = test_ds.map(_preprocess, num_parallel_calls=autotune).prefetch(autotune)

    return train_ds, val_ds, test_ds, class_names


def load_and_preprocess_single_image(image_path: str):
    """
    Load a single image file from disk and apply the exact same resize +
    MobileNetV2 preprocessing used during training, for inference-time
    consistency.

    Args:
        image_path: Path to a screenshot image file (PNG/JPEG).

    Returns:
        A numpy array of shape (1, H, W, 3), ready to feed to the
        Screenshot Model for prediction.
    """
    image = tf.io.read_file(image_path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, SCREENSHOT_IMAGE_SIZE)
    image = tf.expand_dims(image, axis=0)
    image = preprocess_input(image)
    return image.numpy()
