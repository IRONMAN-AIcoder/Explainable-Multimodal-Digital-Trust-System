"""
evaluate_v2v.py

The decisive comparison for the Voice Module's Wav2Vec2 experiment:
evaluates BOTH the original Conv1D+MFCC model and the new Wav2Vec2
classifier on the SAME held-out slice of ElevenLabs/Respeecher data
(the ~25% never used in training by either model — see
data_preprocessing.py's SUPPLEMENTARY_HELDOUT_FRACTION).

This is the answer to "did the Wav2Vec2 approach actually help, or
should we roll back to the original model" — both models are scored on
identical unseen files, broken down by Tool (ElevenLabs/Respeecher) and
Type (TTS/V2V), with three aggregations per model (first-window-only,
max-across-windows, mean-across-windows), matching how the original
external validation was reported so results are directly comparable.

Usage:
    python voice/evaluation/evaluate_v2v.py
"""

import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.voice_config import (  # noqa: E402
    VOICE_MODEL_PATH,
    VOICE_SCALER_PATH,
    VOICE_SUPPLEMENTARY_EVAL_DIR,
    WAV2VEC2_CLASSIFIER_MODEL_PATH,
    WAV2VEC2_SCALER_PATH,
    WAV2VEC2_V2V_EVAL_DIR,
)
from EMDTS.voice.preprocessing.audio_feature_extractor import (  # noqa: E402
    extract_features_from_window,
    load_audio,
    split_into_windows,
)
from EMDTS.voice.preprocessing.data_preprocessing import (  # noqa: E402
    load_supplementary_heldout_dataset,
)
from EMDTS.voice.preprocessing.wav2vec2_feature_extractor import (  # noqa: E402
    extract_embedding_from_window,
)


def evaluate_conv1d_model(file_df: pd.DataFrame) -> pd.DataFrame:
    """Run the original Conv1D+MFCC model over every window of every held-out file."""
    if not os.path.exists(VOICE_MODEL_PATH):
        print(f"  Conv1D model not found at {VOICE_MODEL_PATH} — skipping.")
        return None

    model = keras.models.load_model(VOICE_MODEL_PATH)
    scaler = joblib.load(VOICE_SCALER_PATH)

    results = []
    for _, row in file_df.iterrows():
        audio = load_audio(row["path"])
        windows = split_into_windows(audio)
        probs = []
        for w in windows:
            feats = extract_features_from_window(w)
            scaled = scaler.transform(feats).astype(np.float32)
            prob = float(model.predict(np.expand_dims(scaled, 0), verbose=0)[0][0])
            probs.append(prob)
        results.append({
            "audio": os.path.basename(row["path"]),
            "tool": row["tool"], "type": row["type"],
            "first_window_fake_prob": probs[0],
            "max_window_fake_prob": max(probs),
            "mean_window_fake_prob": float(np.mean(probs)),
        })
    return pd.DataFrame(results)


def evaluate_wav2vec2_model(file_df: pd.DataFrame) -> pd.DataFrame:
    """Run the new Wav2Vec2 classifier over every window of every held-out file."""
    if not os.path.exists(WAV2VEC2_CLASSIFIER_MODEL_PATH):
        print(f"  Wav2Vec2 model not found at {WAV2VEC2_CLASSIFIER_MODEL_PATH} — skipping.")
        return None

    model = keras.models.load_model(WAV2VEC2_CLASSIFIER_MODEL_PATH)
    scaler = joblib.load(WAV2VEC2_SCALER_PATH)

    results = []
    for _, row in file_df.iterrows():
        audio = load_audio(row["path"])
        windows = split_into_windows(audio)
        probs = []
        for w in windows:
            emb = extract_embedding_from_window(w)
            scaled = scaler.transform(emb.reshape(1, -1)).astype(np.float32)
            prob = float(model.predict(scaled, verbose=0)[0][0])
            probs.append(prob)
        results.append({
            "audio": os.path.basename(row["path"]),
            "tool": row["tool"], "type": row["type"],
            "first_window_fake_prob": probs[0],
            "max_window_fake_prob": max(probs),
            "mean_window_fake_prob": float(np.mean(probs)),
        })
    return pd.DataFrame(results)


def _detection_rate(series, threshold=0.5):
    return (series >= threshold).mean() * 100


def _summarize(results_df: pd.DataFrame, model_label: str) -> dict:
    summary = {
        "overall": {
            "first_window": _detection_rate(results_df["first_window_fake_prob"]),
            "max_window": _detection_rate(results_df["max_window_fake_prob"]),
            "mean_window": _detection_rate(results_df["mean_window_fake_prob"]),
        },
        "by_tool": {},
        "by_type": {},
    }
    for tool, g in results_df.groupby("tool"):
        summary["by_tool"][tool] = {
            "n": len(g),
            "first_window": _detection_rate(g["first_window_fake_prob"]),
            "max_window": _detection_rate(g["max_window_fake_prob"]),
        }
    for t, g in results_df.groupby("type"):
        summary["by_type"][t] = {
            "n": len(g),
            "first_window": _detection_rate(g["first_window_fake_prob"]),
            "max_window": _detection_rate(g["max_window_fake_prob"]),
        }

    print(f"\n=== {model_label} ===")
    print(f"Overall detection rate: first-window={summary['overall']['first_window']:.1f}%  "
          f"max-window={summary['overall']['max_window']:.1f}%  "
          f"mean-window={summary['overall']['mean_window']:.1f}%")
    for tool, s in summary["by_tool"].items():
        print(f"  {tool} (n={s['n']}): first-window={s['first_window']:.1f}%  "
              f"max-window={s['max_window']:.1f}%")
    for t, s in summary["by_type"].items():
        print(f"  {t} (n={s['n']}): first-window={s['first_window']:.1f}%  "
              f"max-window={s['max_window']:.1f}%")
    return summary


def main():
    os.makedirs(VOICE_SUPPLEMENTARY_EVAL_DIR, exist_ok=True)
    os.makedirs(WAV2VEC2_V2V_EVAL_DIR, exist_ok=True)

    print("Loading held-out V2V evaluation set (never used in training)...")
    file_df = load_supplementary_heldout_dataset()
    print(f"Evaluating {len(file_df)} held-out files against both models...\n")

    start = time.time()
    conv1d_results = evaluate_conv1d_model(file_df)
    wav2vec2_results = evaluate_wav2vec2_model(file_df)
    print(f"\n(evaluation took {time.time()-start:.1f}s)")

    summaries = {}
    if conv1d_results is not None:
        conv1d_results.to_csv(
            os.path.join(VOICE_SUPPLEMENTARY_EVAL_DIR, "conv1d_v2v_results.csv"), index=False
        )
        summaries["conv1d_mfcc"] = _summarize(conv1d_results, "Original Conv1D + MFCC")

    if wav2vec2_results is not None:
        wav2vec2_results.to_csv(
            os.path.join(WAV2VEC2_V2V_EVAL_DIR, "wav2vec2_v2v_results.csv"), index=False
        )
        summaries["wav2vec2"] = _summarize(wav2vec2_results, "New Wav2Vec2 Classifier")

    comparison_path = os.path.join(WAV2VEC2_V2V_EVAL_DIR, "model_comparison.json")
    with open(comparison_path, "w") as f:
        json.dump(summaries, f, indent=2)

    if "conv1d_mfcc" in summaries and "wav2vec2" in summaries:
        old = summaries["conv1d_mfcc"]["overall"]["first_window"]
        new = summaries["wav2vec2"]["overall"]["first_window"]
        print(f"\n{'='*60}")
        print(f"DECISION SUMMARY (first-window detection rate on held-out V2V set):")
        print(f"  Original Conv1D+MFCC: {old:.1f}%")
        print(f"  New Wav2Vec2:         {new:.1f}%")
        print(f"  Change: {new - old:+.1f} percentage points")
        print(f"{'='*60}")

    print(f"\nFull comparison saved to: {comparison_path}")


if __name__ == "__main__":
    main()
