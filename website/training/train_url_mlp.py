"""
train_url_mlp.py

Trains the Website URL Feature Model (MLP) on merged_features_final.xlsx.

Usage:
    python website/training/train_url_mlp.py

Produces:
    - models/website_mlp.keras                     (trained model)
    - models/website_mlp_scaler.joblib              (fitted StandardScaler)
    - models/website_mlp_label_encoder.joblib        (fitted LabelEncoder)
    - models/website_mlp_feature_order.json          (canonical feature order + classes)
    - models/website_mlp_training_history.json       (per-epoch metrics)

This script does NOT evaluate the final model on the held-out test set in
detail — see website/evaluation/evaluate_url_mlp.py for full metrics,
confusion matrix, ROC-AUC, and the required experiment/ablation studies.
"""

import json
import os
import sys
import time

import tensorflow as tf
from tensorflow import keras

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
    MLP_BATCH_SIZE,
    MLP_EARLY_STOPPING_PATIENCE,
    MLP_EPOCHS,
    MODELS_DIR,
    URL_FEATURES_XLSX,
    WEBSITE_MLP_MODEL_PATH,
    WEBSITE_MLP_TRAINING_HISTORY_PATH,
)
from EMDTS.website.models.mlp_model import build_mlp  # noqa: E402
from EMDTS.website.preprocessing.data_preprocessing import prepare_training_data  # noqa: E402


def get_callbacks() -> list:
    """Standard training callbacks: early stopping + best-checkpoint saving."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=MLP_EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=WEBSITE_MLP_MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(3, MLP_EARLY_STOPPING_PATIENCE // 2),
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def main():
    print(f"Loading and preprocessing dataset from: {URL_FEATURES_XLSX}")
    data = prepare_training_data(URL_FEATURES_XLSX)

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    print(f"Train samples: {len(X_train)} | Val samples: {len(X_val)} "
          f"| Test samples: {len(data['X_test'])}")
    print(f"Feature dimension: {X_train.shape[1]}")
    print(f"Label classes: {list(data['encoder'].classes_)}")

    model = build_mlp(input_dim=X_train.shape[1])
    model.summary()

    start_time = time.time()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=MLP_EPOCHS,
        batch_size=MLP_BATCH_SIZE,
        callbacks=get_callbacks(),
        verbose=2,
    )
    training_time_seconds = time.time() - start_time

    # ModelCheckpoint already saved the best model to WEBSITE_MLP_MODEL_PATH,
    # but save explicitly too in case early stopping restored weights that
    # differ from the last checkpointed epoch.
    model.save(WEBSITE_MLP_MODEL_PATH)
    print(f"Model saved to {WEBSITE_MLP_MODEL_PATH}")

    history_payload = {
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "training_time_seconds": training_time_seconds,
        "epochs_run": len(history.history["loss"]),
        "batch_size": MLP_BATCH_SIZE,
    }
    with open(WEBSITE_MLP_TRAINING_HISTORY_PATH, "w") as f:
        json.dump(history_payload, f, indent=2)
    print(f"Training history saved to {WEBSITE_MLP_TRAINING_HISTORY_PATH}")
    print(f"Total training time: {training_time_seconds:.2f} seconds")


if __name__ == "__main__":
    main()
