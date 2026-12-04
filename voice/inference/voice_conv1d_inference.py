"""
voice_conv1d_inference.py

Real-time inference for the original Conv1D+MFCC model. Implements the
multi-window approach (Option A, decided earlier over making the model
itself accept variable-length input): splits any input clip into
independent 4-second windows, runs the UNCHANGED trained model on each,
and reports both an aggregate verdict and the full per-window breakdown
— so disagreement across a clip is visible rather than hidden behind one
number (this is exactly what caught the 99.97%-confident-Fake window in
one of the WhatsApp test clips that a "first 4 seconds only" check
missed entirely).

Pipeline: Load audio -> split into windows -> extract MFCC/Chroma/ZCR
features per window -> scale -> predict per window -> aggregate ->
structured output.
"""

import json
import os
import sys
from typing import Any, Dict

import joblib
import numpy as np
from tensorflow import keras

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.common.structured_output import build_model_output  # noqa: E402
from EMDTS.configs.voice_config import (  # noqa: E402
    CLASSIFICATION_THRESHOLD,
    MAX_AUDIO_SAMPLES,
    MODEL_NAME_VOICE_CONV1D,
    N_CHROMA,
    N_MFCC,
    SAMPLE_RATE,
    VOICE_MODEL_PATH,
    VOICE_SCALER_PATH,
)
from EMDTS.voice.preprocessing.audio_feature_extractor import (  # noqa: E402
    extract_features_from_window,
    load_audio,
    split_into_windows,
)

# Named labels for the 26 feature columns extract_features_from_window
# actually produces — confirmed from that function's own construction
# (np.vstack((mfcc, chroma, zcr)).T): N_MFCC (13) MFCC coefficients,
# then N_CHROMA (12) chroma bins, then 1 Zero Crossing Rate column, in
# that exact order. Built once at import time rather than per-call.
#
# Unlike Email/Document's occlusion-derived word/segment importance,
# these aren't ranked by impact — there's no equivalently cheap,
# well-grounded "importance" ordering for continuous acoustic features
# the way there is for discrete words/characters (that would mean
# perturbing each coefficient's value and re-predicting, a materially
# different and more involved technique than masking a token). All 26
# are reported unconditionally instead, exactly mirroring how Website
# surfaces its own complete 17-feature input rather than a "top" subset
# — this IS the model's real input, not a derived importance ranking.
_FEATURE_COLUMN_LABELS = (
    [f"MFCC {i + 1} (mean)" for i in range(N_MFCC)]
    + [f"Chroma {i + 1} (mean)" for i in range(N_CHROMA)]
    + ["Zero Crossing Rate (mean)"]
)


class VoiceConv1DPredictor:
    """
    Loads the trained Conv1D model and its scaler once, then serves
    multi-window predictions for arbitrary-length audio files.

    Raises FileNotFoundError at construction time if the model or scaler
    hasn't been trained/saved yet.
    """

    def __init__(
        self,
        model_path: str = VOICE_MODEL_PATH,
        scaler_path: str = VOICE_SCALER_PATH,
    ):
        for path, name in [(model_path, "model"), (scaler_path, "scaler")]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Required Conv1D {name} artifact not found at {path}. "
                    f"Run voice/training/train_conv1d.py first."
                )
        self.model = keras.models.load_model(model_path)
        self.scaler = joblib.load(scaler_path)

    def predict(self, audio_path: str) -> Dict[str, Any]:
        """
        Run the full multi-window inference pipeline on an audio file.

        Args:
            audio_path: Path to any audio file librosa can decode.

        Returns:
            A structured output dict matching the canonical EMDTS schema.
            evidence.window_predictions lists every window's own
            prediction (index, time range, fake probability) so
            disagreement across a clip is visible, not just the
            aggregate verdict.
        """
        audio = load_audio(audio_path)
        windows = split_into_windows(audio)

        window_predictions = []
        for i, window in enumerate(windows):
            features = extract_features_from_window(window)  # (TIME_STEPS, 26), raw/unscaled
            scaled = self.scaler.transform(features).astype(np.float32)
            fake_prob = float(self.model.predict(np.expand_dims(scaled, 0), verbose=0)[0][0])

            # Per-window acoustic evidence: mean over time of each of
            # the model's actual 26 raw input features (RAW, not
            # scaled — the scaler's z-score-like output isn't
            # human-interpretable the way "MFCC 3 mean: 4.12" is;
            # exactly parallel to Website reporting raw URL features
            # rather than the MLP's internally-scaled values).
            feature_means = features.mean(axis=0)
            acoustic_features = [
                {"label": label, "value": round(float(value), 6)}
                for label, value in zip(_FEATURE_COLUMN_LABELS, feature_means)
            ]

            window_predictions.append({
                "window_index": i,
                "start_seconds": round(i * MAX_AUDIO_SAMPLES / SAMPLE_RATE, 2),
                "fake_probability": round(fake_prob, 6),
                "acoustic_features": acoustic_features,
            })

        fake_probs = [w["fake_probability"] for w in window_predictions]
        mean_fake_prob = float(np.mean(fake_probs))
        max_fake_prob = float(np.max(fake_probs))

        # Final verdict uses MEAN across windows — matches the earlier
        # ablation comparison methodology. max_window_fake_probability is
        # also reported since it's the more conservative ("did ANY
        # segment look fake") view a security analyst may prefer.
        predicted_label = "Fake" if mean_fake_prob >= CLASSIFICATION_THRESHOLD else "Real"
        confidence = mean_fake_prob if predicted_label == "Fake" else 1.0 - mean_fake_prob

        evidence = {
            "num_windows": len(windows),
            "mean_fake_probability": round(mean_fake_prob, 6),
            "max_fake_probability": round(max_fake_prob, 6),
            "window_predictions": window_predictions,
        }

        return build_model_output(
            model_name=MODEL_NAME_VOICE_CONV1D,
            prediction=predicted_label,
            confidence=confidence,
            evidence=evidence,
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python voice_conv1d_inference.py <path_to_audio_file>")
        sys.exit(1)
    predictor = VoiceConv1DPredictor()
    result = predictor.predict(sys.argv[1])
    print(json.dumps(result, indent=2))
