"""
evaluate_document_bilstm.py

Evaluates the trained Document BiLSTM on its held-out test split.

Usage:
    python document/evaluation/evaluate_document_bilstm.py
    python document/evaluation/evaluate_document_bilstm.py --max-per-category 5000

IMPORTANT: --max-per-category must match whatever value was used for
training (train_document_bilstm.py), or this reconstructs a DIFFERENT
dataset split than the model was actually trained on.
"""

import argparse
import json
import os
import sys

import numpy as np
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
from EMDTS.configs.document_config import (  # noqa: E402
    CLASS_NAMES,
    DOCUMENT_BILSTM_MODEL_PATH,
    DOCUMENT_EVAL_DIR,
    DOCUMENT_TRAINING_HISTORY_PATH,
    MAX_FILES_PER_CATEGORY,
)
from EMDTS.document.preprocessing.data_preprocessing import (  # noqa: E402
    prepare_training_data,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-per-category", type=int, default=MAX_FILES_PER_CATEGORY,
        help="MUST match the value used for training. "
             f"Default: {MAX_FILES_PER_CATEGORY}.",
    )
    args = parser.parse_args()

    os.makedirs(DOCUMENT_EVAL_DIR, exist_ok=True)

    print(f"Loading model from {DOCUMENT_BILSTM_MODEL_PATH}")
    model = keras.models.load_model(DOCUMENT_BILSTM_MODEL_PATH)

    print("Re-running preprocessing to reconstruct the held-out test split "
          "(uses cached extracted text if available)...")
    data = prepare_training_data(max_per_category=args.max_per_category)
    X_test, y_test = data["X_test"], data["y_test"]
    encoder = data["encoder"]

    probs = model.predict(X_test, verbose=0)  # shape (n, 2), softmax
    y_pred = probs.argmax(axis=1)

    malicious_index = list(encoder.classes_).index("Malicious")
    y_pred_proba_malicious = probs[:, malicious_index]
    y_test_binary = (y_test == malicious_index).astype(int)
    y_pred_binary = (y_pred == malicious_index).astype(int)

    metrics = compute_classification_metrics(
        y_test_binary, y_pred_binary, y_pred_proba_malicious
    )
    metrics["test_set_size"] = int(len(y_test))
    metrics["class_names"] = CLASS_NAMES

    if os.path.exists(DOCUMENT_TRAINING_HISTORY_PATH):
        with open(DOCUMENT_TRAINING_HISTORY_PATH) as f:
            history_payload = json.load(f)
        metrics["training_time_seconds"] = history_payload.get("training_time_seconds")
        metrics["epochs_run"] = history_payload.get("epochs_run")
        plot_training_curves(
            history_payload["history"], "Document BiLSTM — Training Curves",
            os.path.join(DOCUMENT_EVAL_DIR, "training_curves.png"),
        )

    plot_confusion_matrix(
        y_test_binary, y_pred_binary, CLASS_NAMES,
        "Document BiLSTM — Confusion Matrix (Test Set)",
        os.path.join(DOCUMENT_EVAL_DIR, "confusion_matrix.png"),
    )
    plot_roc_curve(
        y_test_binary, y_pred_proba_malicious,
        "Document BiLSTM — ROC Curve (Test Set)",
        os.path.join(DOCUMENT_EVAL_DIR, "roc_curve.png"),
    )

    # Per-format breakdown: this module spans 4 very different file
    # formats, so an aggregate metric alone could hide a format the
    # model handles poorly (mirrors the per-source breakdowns used
    # throughout this project — Website's ablation, Voice's V2V, etc.).
    test_df = data["test_df"].copy()
    test_df["predicted_malicious"] = y_pred_binary
    test_df["true_malicious"] = y_test_binary
    per_format = test_df.groupby("format").apply(
        lambda g: (g["predicted_malicious"] == g["true_malicious"]).mean()
    )
    print("\nPer-format accuracy (test set):")
    print(per_format)
    metrics["per_format_accuracy"] = per_format.to_dict()

    with open(os.path.join(DOCUMENT_EVAL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(
        {k: v for k, v in metrics.items() if k != "classification_report"}, indent=2,
    ))
    print(f"\nFull evaluation artifacts saved to: {DOCUMENT_EVAL_DIR}")


if __name__ == "__main__":
    main()
