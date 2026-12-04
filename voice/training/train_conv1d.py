"""
train_conv1d.py

Trains the Voice Module's original Conv1D model — same architecture as
the validated prototype (voice/models/conv1d_model.py), now trained on
prototype_dataset + the ElevenLabs/Respeecher supplementary training
split (75% of those 600 files; the other 25% is held out for fair
evaluation — see voice/evaluation/evaluate_v2v.py).

Usage:
    python voice/training/train_conv1d.py

Produces:
    - models/voice_conv1d.keras
    - models/voice_conv1d_scaler.joblib
    - models/voice_conv1d_training_history.json
"""

import json
import os
import sys
import time

from tensorflow import keras

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.voice_config import (  # noqa: E402
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    MODELS_DIR,
    REDUCE_LR_FACTOR,
    REDUCE_LR_MIN_LR,
    REDUCE_LR_PATIENCE,
    VOICE_MODEL_PATH,
    VOICE_TRAINING_HISTORY_PATH,
)
from EMDTS.voice.models.conv1d_model import build_conv1d  # noqa: E402
from EMDTS.voice.preprocessing.data_preprocessing import prepare_training_data  # noqa: E402


def get_callbacks() -> list:
    os.makedirs(MODELS_DIR, exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=VOICE_MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=REDUCE_LR_MIN_LR,
            verbose=1,
        ),
    ]


def main():
    data = prepare_training_data()

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    print(f"\nInput shape: {X_train.shape}")

    model = build_conv1d()
    model.summary()

    start_time = time.time()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=data["class_weight_dict"],
        callbacks=get_callbacks(),
        verbose=2,
    )
    training_time_seconds = time.time() - start_time

    model.save(VOICE_MODEL_PATH)
    print(f"Model saved to {VOICE_MODEL_PATH}")

    history_payload = {
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "training_time_seconds": training_time_seconds,
        "epochs_run": len(history.history["loss"]),
        "batch_size": BATCH_SIZE,
    }
    with open(VOICE_TRAINING_HISTORY_PATH, "w") as f:
        json.dump(history_payload, f, indent=2)
    print(f"Training history saved to {VOICE_TRAINING_HISTORY_PATH}")
    print(f"Total training time: {training_time_seconds:.2f} seconds")


if __name__ == "__main__":
    main()
