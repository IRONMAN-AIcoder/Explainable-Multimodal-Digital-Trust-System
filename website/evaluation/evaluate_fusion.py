"""
evaluate_fusion.py

Evaluates the Website Fusion Module on a PAIRED test set (Experiment 3:
Fusion), and runs the required ablation study comparing:

    Configuration A: URL Model only
    Configuration B: Screenshot Model only
    Configuration C: URL Model + Screenshot Model (Fusion)

against the *same* paired samples, so the Screenshot Model's marginal
contribution can be judged on identical data.

Reads a manifest CSV (see configs.FUSION_TEST_MANIFEST_CSV) with columns:
    <the 17 FEATURE_COLUMNS>, screenshot_path, label

Produces, under outputs/fusion_evaluation/ and outputs/ablation_study/:
    - metrics.json for the Fusion experiment
    - ablation_metrics.json with all three configurations
    - ablation_comparison.png (grouped bar chart, Configs A/B/C)
    - confusion_matrix.png / roc_curve.png for the Fusion configuration

Usage:
    python website/evaluation/evaluate_fusion.py
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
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
    ABLATION_EVAL_DIR,
    FEATURE_COLUMNS,
    FUSION_EVAL_DIR,
    FUSION_SCREENSHOT_MODEL_WEIGHT,
    FUSION_TEST_MANIFEST_CSV,
    FUSION_URL_MODEL_WEIGHT,
    LABEL_COLUMN,
    WEBSITE_MLP_LABEL_ENCODER_PATH,
    WEBSITE_MLP_MODEL_PATH,
    WEBSITE_MLP_SCALER_PATH,
    WEBSITE_SCREENSHOT_LABEL_MAP_PATH,
    WEBSITE_SCREENSHOT_MODEL_PATH,
)
from EMDTS.common.evaluation_utils import (  # noqa: E402
    compute_classification_metrics,
    plot_comparison_bar_chart,
    plot_confusion_matrix,
    plot_roc_curve,
)
from EMDTS.website.preprocessing.screenshot_data_pipeline import (  # noqa: E402
    load_and_preprocess_single_image,
)


def load_manifest(manifest_path: str) -> pd.DataFrame:
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"Fusion test manifest not found at {manifest_path}. "
            f"Experiment 3 (Fusion) and the ablation study need paired "
            f"URL-features + screenshot samples — see the comment above "
            f"FUSION_TEST_MANIFEST_CSV in configs/website_config.py for "
            f"the required column format."
        )
    df = pd.read_csv(manifest_path)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    required = set(FEATURE_COLUMNS + ["screenshot_path", LABEL_COLUMN])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Fusion manifest is missing required columns: {sorted(missing)}."
        )
    return df


def get_url_model_probabilities(df: pd.DataFrame) -> np.ndarray:
    """Run the URL MLP over every row's feature vector, returning P(phishing)."""
    model = keras.models.load_model(WEBSITE_MLP_MODEL_PATH)
    scaler = joblib.load(WEBSITE_MLP_SCALER_PATH)
    encoder = joblib.load(WEBSITE_MLP_LABEL_ENCODER_PATH)

    classes_lower = [str(c).lower() for c in encoder.classes_]
    phishing_index = classes_lower.index("phishing") if "phishing" in classes_lower else 1

    X = scaler.transform(df[FEATURE_COLUMNS].values)
    raw_sigmoid = model.predict(X, verbose=0).flatten()
    return raw_sigmoid if phishing_index == 1 else (1.0 - raw_sigmoid)


def get_screenshot_model_probabilities(df: pd.DataFrame) -> np.ndarray:
    """Run the Screenshot Model over every row's screenshot, returning P(phishing)."""
    model = keras.models.load_model(WEBSITE_SCREENSHOT_MODEL_PATH)
    with open(WEBSITE_SCREENSHOT_LABEL_MAP_PATH) as f:
        class_names = json.load(f)["class_names"]
    classes_lower = [c.lower() for c in class_names]
    phishing_index = classes_lower.index("phishing") if "phishing" in classes_lower else 1

    probs = []
    for path in df["screenshot_path"]:
        image_array = load_and_preprocess_single_image(path)
        raw_sigmoid = float(model.predict(image_array, verbose=0)[0][0])
        probs.append(raw_sigmoid if phishing_index == 1 else 1.0 - raw_sigmoid)
    return np.array(probs)


def get_true_labels(df: pd.DataFrame) -> np.ndarray:
    """Binary ground truth: 1 = phishing, 0 = legitimate (case-insensitive)."""
    return (df[LABEL_COLUMN].astype(str).str.lower() == "phishing").astype(int).values


def main():
    os.makedirs(FUSION_EVAL_DIR, exist_ok=True)
    os.makedirs(ABLATION_EVAL_DIR, exist_ok=True)

    print(f"Loading paired fusion test manifest from {FUSION_TEST_MANIFEST_CSV}")
    df = load_manifest(FUSION_TEST_MANIFEST_CSV)
    y_true = get_true_labels(df)
    class_names = ["legitimate", "phishing"]

    print(f"Running URL Model over {len(df)} paired samples...")
    url_probs = get_url_model_probabilities(df)

    print(f"Running Screenshot Model over {len(df)} paired samples...")
    screenshot_probs = get_screenshot_model_probabilities(df)

    total_weight = FUSION_URL_MODEL_WEIGHT + FUSION_SCREENSHOT_MODEL_WEIGHT
    url_weight = FUSION_URL_MODEL_WEIGHT / total_weight
    screenshot_weight = FUSION_SCREENSHOT_MODEL_WEIGHT / total_weight
    fused_probs = url_weight * url_probs + screenshot_weight * screenshot_probs

    configurations = {
        "Config A (URL only)": url_probs,
        "Config B (Screenshot only)": screenshot_probs,
        "Config C (Fusion)": fused_probs,
    }

    ablation_results = {}
    for config_name, probs in configurations.items():
        y_pred = (probs >= 0.5).astype(int)
        ablation_results[config_name] = compute_classification_metrics(
            y_true, y_pred, probs
        )
        print(f"\n{config_name}:")
        print(json.dumps(
            {k: v for k, v in ablation_results[config_name].items()
             if k != "classification_report"},
            indent=2,
        ))

    with open(os.path.join(ABLATION_EVAL_DIR, "ablation_metrics.json"), "w") as f:
        json.dump(ablation_results, f, indent=2)

    plot_comparison_bar_chart(
        ablation_results,
        os.path.join(ABLATION_EVAL_DIR, "ablation_comparison.png"),
    )

    # Full Experiment 3 (Fusion) artifacts, mirroring Experiments 1 & 2.
    fusion_metrics = ablation_results["Config C (Fusion)"]
    fusion_pred = (fused_probs >= 0.5).astype(int)

    with open(os.path.join(FUSION_EVAL_DIR, "metrics.json"), "w") as f:
        json.dump(fusion_metrics, f, indent=2)

    plot_confusion_matrix(
        y_true, fusion_pred, class_names,
        "Website Fusion Module — Confusion Matrix (Test Set)",
        os.path.join(FUSION_EVAL_DIR, "confusion_matrix.png"),
    )
    plot_roc_curve(
        y_true, fused_probs,
        "Website Fusion Module — ROC Curve (Test Set)",
        os.path.join(FUSION_EVAL_DIR, "roc_curve.png"),
    )

    print(f"\nFusion evaluation artifacts saved to: {FUSION_EVAL_DIR}")
    print(f"Ablation study artifacts saved to: {ABLATION_EVAL_DIR}")

    # Decision guidance per spec: "If its contribution is negligible, the
    # project may justify removing it... based on experimental results
    # rather than assumptions." This just surfaces the comparison; the
    # actual keep/remove decision is left to you based on these numbers.
    a_f1 = ablation_results["Config A (URL only)"]["f1_score"]
    c_f1 = ablation_results["Config C (Fusion)"]["f1_score"]
    delta = c_f1 - a_f1
    print(
        f"\nScreenshot Model contribution check: F1 changed by {delta:+.4f} "
        f"when adding the Screenshot Model to URL-only (A: {a_f1:.4f} -> "
        f"C: {c_f1:.4f}). Use this alongside the other metrics in "
        f"ablation_metrics.json to decide whether the Screenshot Model "
        f"earns its place in the final architecture."
    )


if __name__ == "__main__":
    main()
