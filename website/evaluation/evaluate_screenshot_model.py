"""
evaluate_screenshot_model.py

Evaluates the trained Screenshot Model (MobileNetV2) on the held-out test
split. This corresponds to "Experiment 2: Only MobileNetV2" in the
Website Module's required evaluation strategy.

Produces, under outputs/screenshot_model_evaluation/:
    - metrics.json          (accuracy, precision, recall, F1, ROC-AUC,
                              classification report, timing)
    - confusion_matrix.png
    - roc_curve.png
    - training_curves.png  (phase 1 + phase 2 concatenated)

Usage:
    python website/evaluation/evaluate_screenshot_model.py
"""

import json
import os
import sys
import time

import numpy as np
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
    WEBSITE_SCREENSHOT_EVAL_DIR,
    WEBSITE_SCREENSHOT_LABEL_MAP_PATH,
    WEBSITE_SCREENSHOT_MODEL_PATH,
    WEBSITE_SCREENSHOT_TRAINING_HISTORY_PATH,
)
from EMDTS.common.evaluation_utils import (  # noqa: E402
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_curves,
)
from EMDTS.website.preprocessing.screenshot_data_pipeline import load_screenshot_datasets  # noqa: E402


def evaluate(model=None, test_ds=None, class_names=None) -> dict:
    """
    Core evaluation logic, importable by evaluate_fusion.py. If arguments
    are omitted, loads everything from disk (standalone mode).

    Returns a dict with the metrics plus raw y_pred_proba/y_pred/y_test/
    class_names for downstream fusion use.
    """
    if model is None:
        model = keras.models.load_model(WEBSITE_SCREENSHOT_MODEL_PATH)
    if test_ds is None or class_names is None:
        _, _, test_ds, class_names = load_screenshot_datasets()

    y_test_batches, y_pred_proba_batches = [], []
    start_time = time.time()
    for images, labels in test_ds:
        probs = model.predict(images, verbose=0).flatten()
        y_pred_proba_batches.append(probs)
        y_test_batches.append(labels.numpy().flatten())
    inference_time_seconds = time.time() - start_time

    y_test = np.concatenate(y_test_batches).astype(int)
    y_pred_proba = np.concatenate(y_pred_proba_batches)
    y_pred = (y_pred_proba >= 0.5).astype(int)

    metrics = compute_classification_metrics(y_test, y_pred, y_pred_proba)
    metrics["inference_time_seconds_total"] = inference_time_seconds
    metrics["inference_time_ms_per_sample"] = (
        inference_time_seconds / max(len(y_test), 1)
    ) * 1000
    metrics["test_set_size"] = int(len(y_test))
    metrics["class_names"] = class_names

    return {
        "metrics": metrics,
        "y_pred_proba": y_pred_proba,
        "y_pred": y_pred,
        "y_test": y_test,
        "class_names": class_names,
    }


def main():
    os.makedirs(WEBSITE_SCREENSHOT_EVAL_DIR, exist_ok=True)

    print(f"Loading model from {WEBSITE_SCREENSHOT_MODEL_PATH}")
    result = evaluate()
    metrics = result["metrics"]

    if os.path.exists(WEBSITE_SCREENSHOT_TRAINING_HISTORY_PATH):
        with open(WEBSITE_SCREENSHOT_TRAINING_HISTORY_PATH) as f:
            history_payload = json.load(f)

        # Concatenate phase 1 (head) + phase 2 (fine-tune) histories into
        # one continuous curve for plotting.
        combined_history = {}
        for phase_key in ["history_phase1_head", "history_phase2_fine_tune"]:
            phase_history = history_payload.get(phase_key, {})
            for metric_name, values in phase_history.items():
                combined_history.setdefault(metric_name, []).extend(values)

        metrics["training_time_seconds"] = history_payload.get("training_time_seconds")
        metrics["epochs_run_phase1_head"] = history_payload.get("epochs_run_phase1")
        metrics["epochs_run_phase2_fine_tune"] = history_payload.get("epochs_run_phase2")

        plot_training_curves(
            combined_history,
            "Website Screenshot MobileNetV2 — Training Curves "
            "(phase 1 head + phase 2 fine-tune)",
            os.path.join(WEBSITE_SCREENSHOT_EVAL_DIR, "training_curves.png"),
        )
    else:
        print(
            f"WARNING: training history not found at "
            f"{WEBSITE_SCREENSHOT_TRAINING_HISTORY_PATH}; skipping training curves plot."
        )

    plot_confusion_matrix(
        result["y_test"], result["y_pred"], result["class_names"],
        "Website Screenshot MobileNetV2 — Confusion Matrix (Test Set)",
        os.path.join(WEBSITE_SCREENSHOT_EVAL_DIR, "confusion_matrix.png"),
    )
    plot_roc_curve(
        result["y_test"], result["y_pred_proba"],
        "Website Screenshot MobileNetV2 — ROC Curve (Test Set)",
        os.path.join(WEBSITE_SCREENSHOT_EVAL_DIR, "roc_curve.png"),
    )

    metrics_path = os.path.join(WEBSITE_SCREENSHOT_EVAL_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(
        {k: v for k, v in metrics.items() if k != "classification_report"},
        indent=2,
    ))
    print(f"\nFull evaluation artifacts saved to: {WEBSITE_SCREENSHOT_EVAL_DIR}")


if __name__ == "__main__":
    main()
