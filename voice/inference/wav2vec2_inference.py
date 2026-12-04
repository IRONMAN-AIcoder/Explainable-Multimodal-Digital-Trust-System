"""
wav2vec2_inference.py

Real-time inference for the Wav2Vec2 classifier — same multi-window
approach as voice_conv1d_inference.py (see that module's docstring for
the reasoning), but extracting Wav2Vec2 embeddings per window instead of
MFCC/Chroma/ZCR features.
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
    MODEL_NAME_VOICE_WAV2VEC2,
    SAMPLE_RATE,
    WAV2VEC2_CLASSIFIER_MODEL_PATH,
    WAV2VEC2_SCALER_PATH,
)
from EMDTS.voice.preprocessing.audio_feature_extractor import (  # noqa: E402
    load_audio,
    split_into_windows,
)
from EMDTS.voice.preprocessing.wav2vec2_feature_extractor import (  # noqa: E402
    extract_embedding_from_window,
)


class VoiceWav2Vec2Predictor:
    """
    Loads the trained classifier head and its scaler once (the frozen
    Wav2Vec2 backbone itself is lazily loaded by
    wav2vec2_feature_extractor on first use, and reused across calls).

    Raises FileNotFoundError at construction time if the head model or
    scaler hasn't been trained/saved yet.
    """

    def __init__(
        self,
        model_path: str = WAV2VEC2_CLASSIFIER_MODEL_PATH,
        scaler_path: str = WAV2VEC2_SCALER_PATH,
    ):
        for path, name in [(model_path, "classifier head"), (scaler_path, "scaler")]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Required Wav2Vec2 {name} artifact not found at {path}. "
                    f"Run voice/training/train_wav2vec2_classifier.py first."
                )
        self.model = keras.models.load_model(model_path)
        self.scaler = joblib.load(scaler_path)

    def predict(self, audio_path: str) -> Dict[str, Any]:
        """
        Run the full multi-window inference pipeline on an audio file.

        Args:
            audio_path: Path to any audio file librosa can decode.

        Returns:
            A structured output dict matching the canonical EMDTS schema,
            with the same window_predictions breakdown as the Conv1D
            predictor for consistency.
        """
        audio = load_audio(audio_path)
        windows = split_into_windows(audio)

        window_predictions = []
        for i, window in enumerate(windows):
            embedding = extract_embedding_from_window(window)
            scaled = self.scaler.transform(embedding.reshape(1, -1)).astype(np.float32)
            fake_prob = float(self.model.predict(scaled, verbose=0)[0][0])
            window_predictions.append({
                "window_index": i,
                "start_seconds": round(i * MAX_AUDIO_SAMPLES / SAMPLE_RATE, 2),
                "fake_probability": round(fake_prob, 6),
            })

        fake_probs = [w["fake_probability"] for w in window_predictions]
        mean_fake_prob = float(np.mean(fake_probs))
        max_fake_prob = float(np.max(fake_probs))

        predicted_label = "Fake" if mean_fake_prob >= CLASSIFICATION_THRESHOLD else "Real"
        confidence = mean_fake_prob if predicted_label == "Fake" else 1.0 - mean_fake_prob

        evidence = {
            "num_windows": len(windows),
            "mean_fake_probability": round(mean_fake_prob, 6),
            "max_fake_probability": round(max_fake_prob, 6),
            "window_predictions": window_predictions,
        }

        return build_model_output(
            model_name=MODEL_NAME_VOICE_WAV2VEC2,
            prediction=predicted_label,
            confidence=confidence,
            evidence=evidence,
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python wav2vec2_inference.py <path_to_audio_file>")
        sys.exit(1)
    predictor = VoiceWav2Vec2Predictor()
    result = predictor.predict(sys.argv[1])
    print(json.dumps(result, indent=2))
