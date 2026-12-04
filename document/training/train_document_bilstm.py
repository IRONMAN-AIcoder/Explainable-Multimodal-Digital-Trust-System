"""
train_document_bilstm.py

Trains the Document Module's character-level BiLSTM classifier.

Usage:
    python document/training/train_document_bilstm.py
    python document/training/train_document_bilstm.py --max-per-category 5000
    python document/training/train_document_bilstm.py --max-per-category 0   # no cap, full dataset

Produces:
    - models/document_bilstm.keras
    - models/document_bilstm_tokenizer.joblib
    - models/document_bilstm_label_encoder.joblib
    - models/document_bilstm_training_history.json
"""

import argparse
import json
import os
import sys
import time

from tensorflow import keras

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.document_config import (  # noqa: E402
    BATCH_SIZE,
    DOCUMENT_BILSTM_MODEL_PATH,
    DOCUMENT_TRAINING_HISTORY_PATH,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    MAX_FILES_PER_CATEGORY,
    MODELS_DIR,
)
from EMDTS.document.models.bilstm_model import build_document_bilstm  # noqa: E402
from EMDTS.document.preprocessing.data_preprocessing import (  # noqa: E402
    prepare_training_data,
)


def get_callbacks() -> list:
    os.makedirs(MODELS_DIR, exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True, verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=DOCUMENT_BILSTM_MODEL_PATH, monitor="val_loss",
            save_best_only=True, verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1,
        ),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-per-category", type=int, default=MAX_FILES_PER_CATEGORY,
        help="Cap on files per (format, label) folder (0 = no cap, use "
             f"the full dataset). Default: {MAX_FILES_PER_CATEGORY}.",
    )
    args = parser.parse_args()

    data = prepare_training_data(max_per_category=args.max_per_category)

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    print(f"\nInput shape: {X_train.shape}")

    model = build_document_bilstm()
    model.summary()

    start_time = time.time()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=get_callbacks(), verbose=2,
    )
    training_time_seconds = time.time() - start_time

    model.save(DOCUMENT_BILSTM_MODEL_PATH)
    print(f"Model saved to {DOCUMENT_BILSTM_MODEL_PATH}")

    history_payload = {
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "training_time_seconds": training_time_seconds,
        "epochs_run": len(history.history["loss"]),
        "batch_size": BATCH_SIZE,
    }
    with open(DOCUMENT_TRAINING_HISTORY_PATH, "w") as f:
        json.dump(history_payload, f, indent=2)
    print(f"Training history saved to {DOCUMENT_TRAINING_HISTORY_PATH}")
    print(f"Total training time: {training_time_seconds:.2f} seconds "
          f"(text extraction/caching time not included above — see the "
          f"preprocessing log)")


if __name__ == "__main__":
    main()
