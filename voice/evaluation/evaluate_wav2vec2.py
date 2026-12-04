"""
evaluate_wav2vec2.py

Evaluates the new Wav2Vec2 classifier on its held-out test split. This
reflects fit to the training distribution generally — for the specific,
decisive Voice-Conversion generalization comparison against the original
Conv1D model, see evaluate_v2v.py instead.

Usage:
    python voice/evaluation/evaluate_wav2vec2.py
"""

import json
import os
import sys

from tensorflow import keras

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.common.evaluation_utils import (  # noqa: E402
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_curves,
)
from EMDTS.configs.voice_config import (  # noqa: E402
    CLASS_NAMES,
    WAV2VEC2_CLASSIFIER_MODEL_PATH,
    WAV2VEC2_EVAL_DIR,
    WAV2VEC2_TRAINING_HISTORY_PATH,
)
from EMDTS.voice.preprocessing.data_preprocessing_wav2vec2 import (  # noqa: E402
    prepare_training_data,
)


def main():
    os.makedirs(WAV2VEC2_EVAL_DIR, exist_ok=True)

    print(f"Loading model from {WAV2VEC2_CLASSIFIER_MODEL_PATH}")
    model = keras.models.load_model(WAV2VEC2_CLASSIFIER_MODEL_PATH)

    print("Re-running preprocessing to reconstruct the held-out test split "
          "(uses cached embeddings if available)...")
    data = prepare_training_data()
    X_test, y_test = data["X_test"], data["y_test"]

    y_pred_proba = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_pred_proba >= 0.5).astype(int)

    metrics = compute_classification_metrics(y_test, y_pred, y_pred_proba)
    metrics["test_set_size"] = int(len(y_test))
    metrics["class_names"] = CLASS_NAMES

    if os.path.exists(WAV2VEC2_TRAINING_HISTORY_PATH):
        with open(WAV2VEC2_TRAINING_HISTORY_PATH) as f:
            history_payload = json.load(f)
        metrics["training_time_seconds"] = history_payload.get("training_time_seconds")
        metrics["epochs_run"] = history_payload.get("epochs_run")
        plot_training_curves(
            history_payload["history"], "Voice Wav2Vec2 — Training Curves",
            os.path.join(WAV2VEC2_EVAL_DIR, "training_curves.png"),
        )

    plot_confusion_matrix(
        y_test, y_pred, CLASS_NAMES,
        "Voice Wav2Vec2 — Confusion Matrix (Test Set)",
        os.path.join(WAV2VEC2_EVAL_DIR, "confusion_matrix.png"),
    )
    plot_roc_curve(
        y_test, y_pred_proba,
        "Voice Wav2Vec2 — ROC Curve (Test Set)",
        os.path.join(WAV2VEC2_EVAL_DIR, "roc_curve.png"),
    )

    with open(os.path.join(WAV2VEC2_EVAL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(
        {k: v for k, v in metrics.items() if k != "classification_report"}, indent=2,
    ))
    print(f"\nFull evaluation artifacts saved to: {WAV2VEC2_EVAL_DIR}")


if __name__ == "__main__":
    main()
