"""
train_email_bilstm.py

Trains the Email Module's BiLSTM classifier on the combined training
data (CEAS_08 + SpamAssasin + Nigerian_Fraud + Enron).

Usage:
    python email/training/train_email_bilstm.py

Produces:
    - models/email_bilstm.keras                    (trained model)
    - models/email_bilstm_tokenizer.joblib          (fitted tokenizer)
    - models/email_bilstm_label_encoder.joblib      (fitted LabelEncoder)
    - models/email_bilstm_training_history.json     (per-epoch metrics)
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

from EMDTS.configs.email_config import (  # noqa: E402
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    EMAIL_BILSTM_MODEL_PATH,
    EMAIL_TRAINING_HISTORY_PATH,
    EPOCHS,
    MODELS_DIR,
)
from EMDTS.email.models.bilstm_model import build_bilstm  # noqa: E402
from EMDTS.email.preprocessing.data_preprocessing import prepare_training_data  # noqa: E402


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
            filepath=EMAIL_BILSTM_MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, EARLY_STOPPING_PATIENCE // 2),
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def main():
    data = prepare_training_data()

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    print(f"\nClasses: {list(data['encoder'].classes_)}")
    print(f"Sequence shape: {X_train.shape}")

    model = build_bilstm()
    model.summary()

    start_time = time.time()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=get_callbacks(),
        verbose=2,
    )
    training_time_seconds = time.time() - start_time

    model.save(EMAIL_BILSTM_MODEL_PATH)
    print(f"Model saved to {EMAIL_BILSTM_MODEL_PATH}")

    history_payload = {
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "training_time_seconds": training_time_seconds,
        "epochs_run": len(history.history["loss"]),
        "batch_size": BATCH_SIZE,
    }
    with open(EMAIL_TRAINING_HISTORY_PATH, "w") as f:
        json.dump(history_payload, f, indent=2)
    print(f"Training history saved to {EMAIL_TRAINING_HISTORY_PATH}")
    print(f"Total training time: {training_time_seconds:.2f} seconds")


if __name__ == "__main__":
    main()
