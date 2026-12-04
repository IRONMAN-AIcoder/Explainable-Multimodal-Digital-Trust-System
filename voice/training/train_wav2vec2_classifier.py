"""
train_wav2vec2_classifier.py

Trains the small Keras classifier head on top of frozen Wav2Vec2-base
embeddings. The backbone itself is never trained — only this head.

Usage:
    python voice/training/train_wav2vec2_classifier.py

Produces:
    - models/voice_wav2vec2_classifier.keras
    - models/voice_wav2vec2_scaler.joblib
    - models/voice_wav2vec2_training_history.json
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
    MODELS_DIR,
    WAV2VEC2_BATCH_SIZE,
    WAV2VEC2_CLASSIFIER_MODEL_PATH,
    WAV2VEC2_EARLY_STOPPING_PATIENCE,
    WAV2VEC2_EPOCHS,
    WAV2VEC2_TRAINING_HISTORY_PATH,
)
from EMDTS.voice.models.wav2vec2_classifier import build_wav2vec2_classifier  # noqa: E402
from EMDTS.voice.preprocessing.data_preprocessing_wav2vec2 import (  # noqa: E402
    prepare_training_data,
)


def get_callbacks() -> list:
    os.makedirs(MODELS_DIR, exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=WAV2VEC2_EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=WAV2VEC2_CLASSIFIER_MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1,
        ),
    ]


def main():
    data = prepare_training_data()

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    model = build_wav2vec2_classifier()
    model.summary()

    start_time = time.time()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=WAV2VEC2_EPOCHS,
        batch_size=WAV2VEC2_BATCH_SIZE,
        class_weight=data["class_weight_dict"],
        callbacks=get_callbacks(),
        verbose=2,
    )
    training_time_seconds = time.time() - start_time

    model.save(WAV2VEC2_CLASSIFIER_MODEL_PATH)
    print(f"Model saved to {WAV2VEC2_CLASSIFIER_MODEL_PATH}")

    history_payload = {
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "training_time_seconds": training_time_seconds,
        "epochs_run": len(history.history["loss"]),
        "batch_size": WAV2VEC2_BATCH_SIZE,
    }
    with open(WAV2VEC2_TRAINING_HISTORY_PATH, "w") as f:
        json.dump(history_payload, f, indent=2)
    print(f"Training history saved to {WAV2VEC2_TRAINING_HISTORY_PATH}")
    print(f"Total training time: {training_time_seconds:.2f} seconds "
          f"(embedding extraction/caching time not included above — see "
          f"the preprocessing log)")


if __name__ == "__main__":
    main()
