"""
evaluate_external_validation.py

Evaluates the trained Email BiLSTM on the EXTERNAL VALIDATION datasets
(Nazario, Nazario_5, Ling, TREC_05, TREC_06, TREC_07) — none of which the
model was ever trained on. Per spec, this separation must always be
maintained, and this is the number that actually reflects generalization
(evaluate_email_bilstm.py's test-split number only reflects how well the
model fits data drawn from the same 4 training sources).

Each dataset is expected to share the same usable schema as the training
data (subject, body, label). This is CONFIRMED for TREC_07 (same schema
observed during setup) but NOT independently verified for Nazario,
Nazario_5, Ling, TREC_05, or TREC_06 — if any of those differ, this
script reports a clear per-dataset error and continues with the rest
rather than crashing the whole run.

Produces, under outputs/email_bilstm_external_validation/:
    - metrics_per_dataset.json   (one metrics block per successfully-evaluated dataset)
    - comparison_chart.png       (grouped bar chart across all datasets)

Usage:
    python email/evaluation/evaluate_external_validation.py
"""

import json
import os
import sys

import joblib
import pandas as pd
from tensorflow import keras

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.common.evaluation_utils import (  # noqa: E402
    compute_classification_metrics,
    plot_comparison_bar_chart,
)
from EMDTS.configs.email_config import (  # noqa: E402
    EMAIL_BILSTM_MODEL_PATH,
    EMAIL_EXTERNAL_VALIDATION_EVAL_DIR,
    EMAIL_LABEL_ENCODER_PATH,
    EMAIL_TOKENIZER_PATH,
    EXTERNAL_VALIDATION_DATASET_PATHS,
    RAW_LABEL_MAP,
)
from EMDTS.email.preprocessing.csv_loader import robust_read_csv  # noqa: E402
from EMDTS.email.preprocessing.data_preprocessing import (  # noqa: E402
    REQUIRED_COLUMNS,
    clean_dataset,
)
from EMDTS.email.preprocessing.tokenizer_utils import (  # noqa: E402
    load_tokenizer,
    texts_to_padded_sequences,
)


def load_external_dataset(name: str, path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} not found at {path}")

    df = robust_read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"{name} is missing required columns: {sorted(missing)}. "
            f"Available columns: {sorted(df.columns)}. This dataset's "
            f"schema differs from the training datasets' — inspect it "
            f"and adjust this script's loading logic if needed."
        )

    df = df[["subject", "body", "label"]].copy()
    return df


def evaluate_one_dataset(name, path, model, tokenizer, encoder, phishing_index) -> dict:
    df = load_external_dataset(name, path)
    df = clean_dataset(df)
    if len(df) == 0:
        raise ValueError(f"{name} had 0 usable rows after cleaning.")

    X = texts_to_padded_sequences(tokenizer, df["cleaned_text"].tolist())
    y_true = encoder.transform(df["label_name"].values)

    probs = model.predict(X, verbose=0)
    y_pred_proba = probs[:, phishing_index]
    y_pred = probs.argmax(axis=1)

    metrics = compute_classification_metrics(y_true, y_pred, y_pred_proba)
    metrics["dataset_size"] = int(len(df))
    metrics["label_distribution"] = df["label_name"].value_counts().to_dict()
    return metrics


def main():
    os.makedirs(EMAIL_EXTERNAL_VALIDATION_EVAL_DIR, exist_ok=True)

    print(f"Loading model from {EMAIL_BILSTM_MODEL_PATH}")
    model = keras.models.load_model(EMAIL_BILSTM_MODEL_PATH)
    tokenizer = load_tokenizer(EMAIL_TOKENIZER_PATH)
    encoder = joblib.load(EMAIL_LABEL_ENCODER_PATH)

    classes_lower = [str(c).lower() for c in encoder.classes_]
    phishing_index = classes_lower.index("phishing")

    all_results = {}
    errors = {}

    for name, path in EXTERNAL_VALIDATION_DATASET_PATHS.items():
        print(f"\nEvaluating on {name}...")
        try:
            metrics = evaluate_one_dataset(
                name, path, model, tokenizer, encoder, phishing_index
            )
            all_results[name] = metrics
            print(json.dumps(
                {k: v for k, v in metrics.items() if k != "classification_report"},
                indent=2,
            ))
        except Exception as exc:  # noqa: BLE001 — one bad dataset shouldn't kill the rest
            errors[name] = str(exc)
            print(f"  SKIPPED — {exc}")

    if not all_results:
        print("\nNo external validation datasets could be evaluated. "
              "Check dataset paths and schemas.")
        return

    metrics_path = os.path.join(EMAIL_EXTERNAL_VALIDATION_EVAL_DIR, "metrics_per_dataset.json")
    with open(metrics_path, "w") as f:
        json.dump({"results": all_results, "errors": errors}, f, indent=2)

    plot_comparison_bar_chart(
        all_results,
        os.path.join(EMAIL_EXTERNAL_VALIDATION_EVAL_DIR, "comparison_chart.png"),
    )

    print(f"\n{'='*60}")
    print("SUMMARY (external validation — never trained on this data):")
    for name, metrics in all_results.items():
        print(f"  {name}: accuracy={metrics['accuracy']:.4f}, "
              f"F1={metrics['f1_score']:.4f}, ROC-AUC={metrics['roc_auc']:.4f}")
    if errors:
        print(f"\nSkipped datasets (schema mismatch or missing file): {list(errors.keys())}")
    print(f"\nFull results saved to: {EMAIL_EXTERNAL_VALIDATION_EVAL_DIR}")


if __name__ == "__main__":
    main()
