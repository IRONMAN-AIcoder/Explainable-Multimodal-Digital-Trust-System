"""
train_screenshot_model.py

Trains the Website Screenshot Model (MobileNetV2) using two-phase transfer
learning:
    Phase 1: train the classification head only (backbone frozen)
    Phase 2: unfreeze the top backbone layers and fine-tune at a low LR

Usage:
    python website/training/train_screenshot_model.py

Produces:
    - models/mobilenetv2.keras                       (trained model)
    - models/mobilenetv2_label_map.json               (class name -> index)
    - models/mobilenetv2_training_history.json        (per-epoch metrics, both phases)
"""

import json
import os
import sys
import time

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
    MODELS_DIR,
    SCREENSHOT_EARLY_STOPPING_PATIENCE,
    SCREENSHOT_EPOCHS_FINE_TUNE,
    SCREENSHOT_EPOCHS_HEAD,
    WEBSITE_SCREENSHOT_LABEL_MAP_PATH,
    WEBSITE_SCREENSHOT_MODEL_PATH,
    WEBSITE_SCREENSHOT_TRAINING_HISTORY_PATH,
)
from EMDTS.website.models.mobilenetv2_model import (  # noqa: E402
    build_mobilenetv2,
    unfreeze_for_fine_tuning,
)
from EMDTS.website.preprocessing.screenshot_data_pipeline import load_screenshot_datasets  # noqa: E402


def get_callbacks(patience: int) -> list:
    os.makedirs(MODELS_DIR, exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=WEBSITE_SCREENSHOT_MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, patience // 2),
            min_lr=1e-7,
            verbose=1,
        ),
    ]


def main():
    print("Loading screenshot datasets...")
    train_ds, val_ds, test_ds, class_names = load_screenshot_datasets()
    print(f"Classes (index order): {class_names}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(WEBSITE_SCREENSHOT_LABEL_MAP_PATH, "w") as f:
        json.dump({"class_names": class_names}, f, indent=2)

    model = build_mobilenetv2()
    model.summary()

    start_time = time.time()

    print("\n=== Phase 1: training classification head (backbone frozen) ===")
    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=SCREENSHOT_EPOCHS_HEAD,
        callbacks=get_callbacks(SCREENSHOT_EARLY_STOPPING_PATIENCE),
        shuffle=False,  # already shuffled by image_dataset_from_directory
        verbose=2,
    )

    print("\n=== Phase 2: fine-tuning top backbone layers ===")
    unfreeze_for_fine_tuning(model)
    history_fine_tune = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=SCREENSHOT_EPOCHS_FINE_TUNE,
        callbacks=get_callbacks(SCREENSHOT_EARLY_STOPPING_PATIENCE),
        shuffle=False,  # already shuffled by image_dataset_from_directory
        verbose=2,
    )

    training_time_seconds = time.time() - start_time

    model.save(WEBSITE_SCREENSHOT_MODEL_PATH)
    print(f"Model saved to {WEBSITE_SCREENSHOT_MODEL_PATH}")

    def _serialize(history_obj):
        return {k: [float(v) for v in vals] for k, vals in history_obj.history.items()}

    history_payload = {
        "history_phase1_head": _serialize(history_head),
        "history_phase2_fine_tune": _serialize(history_fine_tune),
        "training_time_seconds": training_time_seconds,
        "epochs_run_phase1": len(history_head.history["loss"]),
        "epochs_run_phase2": len(history_fine_tune.history["loss"]),
        "class_names": class_names,
    }
    with open(WEBSITE_SCREENSHOT_TRAINING_HISTORY_PATH, "w") as f:
        json.dump(history_payload, f, indent=2)
    print(f"Training history saved to {WEBSITE_SCREENSHOT_TRAINING_HISTORY_PATH}")
    print(f"Total training time: {training_time_seconds:.2f} seconds")


if __name__ == "__main__":
    main()
