"""
evaluate_url_mlp.py

Evaluates the trained Website URL MLP on the held-out test split.
This corresponds to "Experiment 1: Only MLP" in the Website Module's
required evaluation strategy. Shares metric/plot computation with
evaluate_screenshot_model.py, evaluate_fusion.py, and the Email Module's
evaluate_email_bilstm.py (see common/evaluation_utils.py) to keep
evaluation consistent and comparable across modules.

Produces, under outputs/website_mlp_evaluation/:
    - metrics.json          (accuracy, precision, recall, F1, ROC-AUC,
                              classification report, timing)
    - confusion_matrix.png
    - roc_curve.png
    - training_curves.png

Usage:
    python website/evaluation/evaluate_url_mlp.py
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
    URL_FEATURES_XLSX,
    WEBSITE_MLP_EVAL_DIR,
    WEBSITE_MLP_MODEL_PATH,
    WEBSITE_MLP_TRAINING_HISTORY_PATH,
)
from EMDTS.common.evaluation_utils import (  # noqa: E402
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_curves,
)
from EMDTS.website.preprocessing.data_preprocessing import prepare_training_data  # noqa: E402


def evaluate(model=None, X_test=None, y_test=None, class_names=None) -> dict:
    """
    Core evaluation logic, importable by evaluate_fusion.py so Experiment 3
    can reuse Experiment 1's already-computed predictions instead of
    reloading/re-predicting. If arguments are omitted, loads everything
    from disk (standalone mode).

    Returns a dict with the metrics plus raw y_pred_proba/y_pred/y_test/
    class_names for downstream fusion use.
    """
    if model is None:
        model = keras.models.load_model(WEBSITE_MLP_MODEL_PATH)
    if X_test is None or y_test is None or class_names is None:
        data = prepare_training_data(URL_FEATURES_XLSX)
        X_test, y_test = data["X_test"], data["y_test"]
        class_names = list(data["encoder"].classes_)

    start_time = time.time()
    y_pred_proba = model.predict(X_test, verbose=0).flatten()
    inference_time_seconds = time.time() - start_time

    y_pred = (y_pred_proba >= 0.5).astype(int)
    metrics = compute_classification_metrics(y_test, y_pred, y_pred_proba)
    metrics["inference_time_seconds_total"] = inference_time_seconds
    metrics["inference_time_ms_per_sample"] = (
        inference_time_seconds / max(len(X_test), 1)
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
    os.makedirs(WEBSITE_MLP_EVAL_DIR, exist_ok=True)

    print(f"Loading model from {WEBSITE_MLP_MODEL_PATH}")
    print(f"Re-running preprocessing to reconstruct the held-out test split "
          f"from {URL_FEATURES_XLSX}")
    result = evaluate()
    metrics = result["metrics"]

    if os.path.exists(WEBSITE_MLP_TRAINING_HISTORY_PATH):
        with open(WEBSITE_MLP_TRAINING_HISTORY_PATH) as f:
            training_history_payload = json.load(f)
        metrics["training_time_seconds"] = training_history_payload.get(
            "training_time_seconds"
        )
        metrics["epochs_run"] = training_history_payload.get("epochs_run")
        plot_training_curves(
            training_history_payload["history"],
            "Website URL MLP — Training Curves",
            os.path.join(WEBSITE_MLP_EVAL_DIR, "training_curves.png"),
        )
    else:
        print(
            f"WARNING: training history not found at "
            f"{WEBSITE_MLP_TRAINING_HISTORY_PATH}; skipping training curves plot."
        )

    plot_confusion_matrix(
        result["y_test"], result["y_pred"], result["class_names"],
        "Website URL MLP — Confusion Matrix (Test Set)",
        os.path.join(WEBSITE_MLP_EVAL_DIR, "confusion_matrix.png"),
    )
    plot_roc_curve(
        result["y_test"], result["y_pred_proba"],
        "Website URL MLP — ROC Curve (Test Set)",
        os.path.join(WEBSITE_MLP_EVAL_DIR, "roc_curve.png"),
    )

    metrics_path = os.path.join(WEBSITE_MLP_EVAL_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(
        {k: v for k, v in metrics.items() if k != "classification_report"},
        indent=2,
    ))
    print(f"\nFull evaluation artifacts saved to: {WEBSITE_MLP_EVAL_DIR}")


if __name__ == "__main__":
    main()
