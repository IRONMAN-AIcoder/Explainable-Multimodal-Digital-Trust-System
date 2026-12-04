"""
feedback/review_and_install_retrained_model.py

The other half of the retraining loop kaggle_retrain_automation.py
deliberately stops short of. Once a REAL (non-dry-run) run has
finished and its artifacts are sitting in
EMDTS/outputs/kaggle_automation/<modality>/output/, this:
    1. Extracts <modality>_trained_artifacts.zip
    2. Prints the new model's evaluation metrics next to whatever your
       CURRENTLY-DEPLOYED model's own last evaluation was (read from
       EMDTS/outputs/<eval_folder>/metrics.json locally — only as
       fresh as the last time you ran that evaluation script yourself;
       if you never have, there's nothing to compare against and this
       says so rather than pretending)
    3. Asks, per model, whether to install it — only on an explicit
       "yes" does it copy the new file(s) into models/, and only after
       backing up whatever was already there (models/<name>.backup_
       <timestamp>) so nothing is ever lost to a bad decision

Never runs automatically as part of kaggle_retrain_automation.py, and
never installs anything without you looking at the numbers first and
saying yes.

Model file names and evaluation folder names below are confirmed
directly from configs/document_config.py, configs/email_config.py,
configs/voice_config.py, configs/website_config.py, and each
evaluation script's own docstring — not guessed. Voice's Wav2Vec2
model is deliberately left out of the installable list: everything in
this project's live inference path uses VoiceConv1DPredictor
specifically (confirmed throughout this whole build), so Wav2Vec2
stays a research comparison, not something this offers to deploy.

Usage:
    python EMDTS/feedback/review_and_install_retrained_model.py --modality document

Run from the parent of EMDTS/ (same convention as every other script
in this project), after a real kaggle_retrain_automation.py run has
actually completed for that modality.
"""

import argparse
import json
import os
import shutil
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# The five keys confirmed present in EVERY evaluation script's
# metrics.json this session (checked directly, not assumed) — the
# reliable common core to always show. Additional modality-specific
# keys (per_format_accuracy, inference_time_ms_per_sample, epochs_run,
# etc.) are shown too, whenever a given metrics.json happens to have
# them, rather than hardcoding a fixed full list that would silently
# miss or mismatch some models' own extras.
_CORE_METRICS = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]

MODEL_CONFIG = {
    "document": [
        {
            "label": "Document BiLSTM",
            "eval_folder": "document_bilstm_evaluation",
            "install_files": [
                "document_bilstm.keras",
                "document_bilstm_tokenizer.joblib",
                "document_bilstm_label_encoder.joblib",
            ],
        },
    ],
    "email": [
        {
            "label": "Email BiLSTM",
            "eval_folder": "email_bilstm_evaluation",
            "install_files": [
                "email_bilstm.keras",
                "email_bilstm_tokenizer.joblib",
                "email_bilstm_label_encoder.joblib",
            ],
        },
    ],
    "voice": [
        {
            "label": "Voice Conv1D (the model actually used for live predictions)",
            "eval_folder": "voice_conv1d_evaluation",
            "install_files": [
                "voice_conv1d.keras",
                "voice_conv1d_scaler.joblib",
            ],
        },
    ],
    "website": [
        {
            "label": "Website URL MLP",
            "eval_folder": "website_mlp_evaluation",
            "install_files": [
                "website_mlp.keras",
                "website_mlp_scaler.joblib",
                "website_mlp_label_encoder.joblib",
                "website_mlp_feature_order.json",
            ],
        },
        {
            "label": "Website Screenshot Model",
            "eval_folder": "screenshot_model_evaluation",
            "install_files": [
                "mobilenetv2.keras",
                "mobilenetv2_label_map.json",
            ],
        },
    ],
}

ARTIFACT_ZIP_NAMES = {
    "document": "document_trained_artifacts.zip",
    "email": "email_trained_artifacts.zip",
    "voice": "voice_trained_artifacts.zip",
    "website": "website_trained_artifacts.zip",
}


def _load_metrics(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _print_comparison(label: str, old_metrics: Optional[Dict[str, Any]], new_metrics: Optional[Dict[str, Any]]) -> None:
    print(f"\n--- {label} ---")
    if new_metrics is None:
        print("  New model's metrics.json not found in the downloaded artifacts — can't compare. Check the zip contents.")
        return
    if old_metrics is None:
        print("  No local baseline to compare against (you haven't run this evaluation script locally, or models/ is empty).")
        print("  New model's metrics:")
        keys = _CORE_METRICS + [k for k in new_metrics if k not in _CORE_METRICS and k != "classification_report" and not isinstance(new_metrics[k], dict)]
        for key in keys:
            if key in new_metrics:
                print(f"    {key}: {new_metrics[key]}")
        return

    all_keys = _CORE_METRICS + sorted(
        k for k in set(old_metrics) | set(new_metrics)
        if k not in _CORE_METRICS and k not in ("classification_report", "class_names")
        and not isinstance(old_metrics.get(k, new_metrics.get(k)), (dict, list))
    )
    print(f"  {'metric':<28} {'current (deployed)':<22} {'new (retrained)':<22} change")
    for key in all_keys:
        old_val = old_metrics.get(key)
        new_val = new_metrics.get(key)
        if old_val is None and new_val is None:
            continue
        change = ""
        if isinstance(old_val, (int, float)) and isinstance(new_val, (int, float)):
            delta = new_val - old_val
            change = f"{'+' if delta >= 0 else ''}{delta:.4f}"
        print(f"  {key:<28} {str(old_val):<22} {str(new_val):<22} {change}")


def _backup_and_install(models_dir: str, extracted_dir: str, filename: str) -> None:
    src = os.path.join(extracted_dir, "models", filename)
    if not os.path.exists(src):
        # Fall back to a flat zip layout, in case the archive wasn't
        # nested under models/ the way the notebook's own zip cell lists it.
        src = os.path.join(extracted_dir, filename)
    if not os.path.exists(src):
        print(f"    SKIPPED {filename}: not found in the downloaded artifacts.")
        return

    dest = os.path.join(models_dir, filename)
    if os.path.exists(dest):
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_path = f"{dest}.backup_{timestamp}"
        shutil.copy2(dest, backup_path)
        print(f"    Backed up existing {filename} -> {os.path.basename(backup_path)}")
    shutil.copy2(src, dest)
    print(f"    Installed {filename}")


def review_and_install(modality: str) -> None:
    if modality not in MODEL_CONFIG:
        raise ValueError(f"Unknown modality {modality!r} — choose from {sorted(MODEL_CONFIG)}")

    output_dir = os.path.join(_PROJECT_ROOT, "EMDTS", "outputs", "kaggle_automation", modality, "output")
    zip_path = os.path.join(output_dir, ARTIFACT_ZIP_NAMES[modality])
    if not os.path.exists(zip_path):
        print(f"{zip_path} doesn't exist — run kaggle_retrain_automation.py for {modality!r} (without --dry-run) first, "
              f"and make sure it actually reached the 'Downloading results' step.")
        return

    extracted_dir = os.path.join(output_dir, "extracted")
    if os.path.isdir(extracted_dir):
        shutil.rmtree(extracted_dir)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(extracted_dir)
    print(f"Extracted {zip_path} -> {extracted_dir}")

    models_dir = os.path.join(_PROJECT_ROOT, "EMDTS", "models")
    local_outputs_dir = os.path.join(_PROJECT_ROOT, "EMDTS", "outputs")

    to_install: List[Dict[str, Any]] = []
    for model in MODEL_CONFIG[modality]:
        old_metrics_path = os.path.join(local_outputs_dir, model["eval_folder"], "metrics.json")
        new_metrics_path = os.path.join(extracted_dir, "outputs", model["eval_folder"], "metrics.json")
        old_metrics = _load_metrics(old_metrics_path)
        new_metrics = _load_metrics(new_metrics_path)
        _print_comparison(model["label"], old_metrics, new_metrics)
        if new_metrics is not None:
            to_install.append(model)

    if not to_install:
        print("\nNothing with readable new metrics to install. Check the extracted folder yourself:")
        print(f"  {extracted_dir}")
        return

    print("\n" + "=" * 60)
    for model in to_install:
        answer = input(f"\nInstall {model['label']} into models/? Type 'yes' to install, anything else to skip: ").strip().lower()
        if answer != "yes":
            print(f"  Skipped {model['label']}.")
            continue
        for filename in model["install_files"]:
            _backup_and_install(models_dir, extracted_dir, filename)

    print("\nDone. Any file this replaced has a .backup_<timestamp> copy sitting next to it in models/ if you need to revert.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modality", required=True, choices=sorted(MODEL_CONFIG), help="Which modality's retrained artifacts to review")
    args = parser.parse_args()
    review_and_install(args.modality)


if __name__ == "__main__":
    main()
