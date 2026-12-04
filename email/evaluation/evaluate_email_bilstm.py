"""
evaluate_email_bilstm.py

Evaluates the trained Email BiLSTM on the held-out test split (from the
same 4 training datasets — CEAS_08/SpamAssasin/Nigerian_Fraud/Enron).

For evaluation on the separate EXTERNAL VALIDATION datasets (Nazario,
Nazario_5, Ling, TREC_05/06/07 — never trained on), see
evaluate_external_validation.py instead; that's the number that actually
matters for judging generalization, per spec.

Produces, under outputs/email_bilstm_evaluation/:
    - metrics.json
    - confusion_matrix.png
    - roc_curve.png
    - training_curves.png

Usage:
    python email/evaluation/evaluate_email_bilstm.py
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
    EMAIL_BILSTM_MODEL_PATH,
    EMAIL_EVAL_DIR,
    EMAIL_TRAINING_HISTORY_PATH,
)
from EMDTS.email.preprocessing.data_preprocessing import prepare_training_data  # noqa: E402
from EMDTS.common.evaluation_utils import (  # noqa: E402
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_curves,
)


def evaluate(model=None, X_test=None, y_test=None, class_names=None) -> dict:
    """Core evaluation logic. Loads from disk if arguments are omitted."""
    if model is None:
        model = keras.models.load_model(EMAIL_BILSTM_MODEL_PATH)
    if X_test is None or y_test is None or class_names is None:
        data = prepare_training_data()
        X_test, y_test = data["X_test"], data["y_test"]
        class_names = list(data["encoder"].classes_)

    phishing_index = class_names.index("Phishing") if "Phishing" in class_names else 1

    start_time = time.time()
    probs = model.predict(X_test, verbose=0)  # shape (n, 2), softmax
    inference_time_seconds = time.time() - start_time

    y_pred_proba = probs[:, phishing_index]  # P(phishing), for ROC-AUC
    y_pred = probs.argmax(axis=1)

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
    os.makedirs(EMAIL_EVAL_DIR, exist_ok=True)

    print(f"Loading model from {EMAIL_BILSTM_MODEL_PATH}")
    print("Re-running preprocessing to reconstruct the held-out test split...")
    result = evaluate()
    metrics = result["metrics"]

    if os.path.exists(EMAIL_TRAINING_HISTORY_PATH):
        with open(EMAIL_TRAINING_HISTORY_PATH) as f:
            training_history_payload = json.load(f)
        metrics["training_time_seconds"] = training_history_payload.get("training_time_seconds")
        metrics["epochs_run"] = training_history_payload.get("epochs_run")
        plot_training_curves(
            training_history_payload["history"],
            "Email BiLSTM — Training Curves",
            os.path.join(EMAIL_EVAL_DIR, "training_curves.png"),
        )
    else:
        print(f"WARNING: training history not found at {EMAIL_TRAINING_HISTORY_PATH}")

    plot_confusion_matrix(
        result["y_test"], result["y_pred"], result["class_names"],
        "Email BiLSTM — Confusion Matrix (Test Set)",
        os.path.join(EMAIL_EVAL_DIR, "confusion_matrix.png"),
    )
    plot_roc_curve(
        result["y_test"], result["y_pred_proba"],
        "Email BiLSTM — ROC Curve (Test Set)",
        os.path.join(EMAIL_EVAL_DIR, "roc_curve.png"),
    )

    metrics_path = os.path.join(EMAIL_EVAL_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(
        {k: v for k, v in metrics.items() if k != "classification_report"},
        indent=2,
    ))
    print(f"\nFull evaluation artifacts saved to: {EMAIL_EVAL_DIR}")


if __name__ == "__main__":
    main()
