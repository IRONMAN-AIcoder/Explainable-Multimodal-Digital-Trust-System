"""
url_mlp_inference.py

Inference pipeline for the Website URL Feature Model (MLP).

Pipeline: Load model -> Load preprocessing objects -> Preprocess input ->
Predict -> Generate confidence -> Return structured output.

This module is completely separate from training code (per project spec).
It is the piece that will eventually be called by the Website Fusion
Module (alongside the Screenshot Model) and, ultimately, by the Flask
backend's POST /api/website endpoint.

Usage:
    from EMDTS.website.inference.url_mlp_inference import URLMLPPredictor
    predictor = URLMLPPredictor()
    result = predictor.predict("https://example.com")
"""

import os
import sys
from typing import Any, Dict

import joblib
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
    MODEL_NAME_URL_MLP,
    WEBSITE_MLP_LABEL_ENCODER_PATH,
    WEBSITE_MLP_MODEL_PATH,
    WEBSITE_MLP_SCALER_PATH,
)
from EMDTS.website.preprocessing.url_feature_extractor import (  # noqa: E402
    extract_url_features,
    features_to_vector,
)
from EMDTS.common.structured_output import build_model_output  # noqa: E402


class URLMLPPredictor:
    """
    Loads the trained Website URL MLP and its preprocessing artifacts once,
    then serves predictions for arbitrary URLs.

    Raises FileNotFoundError at construction time if the model or any
    required preprocessing artifact has not been trained/saved yet — this
    fails fast and loudly rather than silently predicting with an
    untrained model.
    """

    def __init__(
        self,
        model_path: str = WEBSITE_MLP_MODEL_PATH,
        scaler_path: str = WEBSITE_MLP_SCALER_PATH,
        label_encoder_path: str = WEBSITE_MLP_LABEL_ENCODER_PATH,
    ):
        for path, name in [
            (model_path, "model"),
            (scaler_path, "scaler"),
            (label_encoder_path, "label encoder"),
        ]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Required {name} artifact not found at {path}. "
                    f"Run website/training/train_url_mlp.py first."
                )

        self.model = keras.models.load_model(model_path)
        self.scaler = joblib.load(scaler_path)
        self.label_encoder = joblib.load(label_encoder_path)

        # Identify which encoded class index corresponds to "Phishing" so
        # the confidence score always represents phishing probability
        # regardless of how the LabelEncoder happened to sort class names.
        classes_lower = [str(c).lower() for c in self.label_encoder.classes_]
        self._phishing_index = (
            classes_lower.index("phishing") if "phishing" in classes_lower else None
        )

    def predict(self, url: str) -> Dict[str, Any]:
        """
        Run the full inference pipeline for a single URL.

        Args:
            url: Raw URL string, e.g. "https://example.com".

        Returns:
            A structured output dict matching the canonical EMDTS schema
            (see website.utils.structured_output.build_model_output):
            {model, prediction, confidence, evidence, timestamp}

        Errors during feature extraction (invalid URL, unparsable
        hostname) propagate as ValueError — the caller (e.g. the Flask
        route or the Website Fusion Module) is responsible for turning
        that into a user-facing error message, per the project's error
        handling requirements.
        """
        feature_dict = extract_url_features(url)
        hostname = feature_dict.pop("_hostname")

        feature_vector = np.array([features_to_vector(feature_dict)])
        scaled_vector = self.scaler.transform(feature_vector)

        raw_sigmoid_output = float(
            self.model.predict(scaled_vector, verbose=0)[0][0]
        )  # P(class index == 1), per the LabelEncoder's fitted class order

        predicted_label_index = int(raw_sigmoid_output >= 0.5)
        predicted_label = self.label_encoder.inverse_transform(
            [predicted_label_index]
        )[0]

        # Confidence = the model's certainty in whichever class it
        # predicted (index-based, correct regardless of which class
        # happens to be index 1).
        confidence = (
            raw_sigmoid_output
            if predicted_label_index == 1
            else 1.0 - raw_sigmoid_output
        )

        # phishing_probability is a semantic quantity (P(phishing)), which
        # only equals raw_sigmoid_output if "phishing" happens to be class
        # index 1 in the fitted LabelEncoder. Re-derive it correctly so
        # evidence is accurate regardless of the encoder's class ordering.
        if self._phishing_index == 1:
            phishing_probability = raw_sigmoid_output
        elif self._phishing_index == 0:
            phishing_probability = 1.0 - raw_sigmoid_output
        else:
            phishing_probability = None  # no "phishing" class name found

        evidence = {
            "hostname": hostname,
            "features": feature_dict,
            "phishing_probability": (
                round(phishing_probability, 6) if phishing_probability is not None else None
            ),
        }

        return build_model_output(
            model_name=MODEL_NAME_URL_MLP,
            prediction=str(predicted_label),
            confidence=confidence,
            evidence=evidence,
        )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_url = sys.argv[1]
    else:
        test_url = "https://example.com"

    predictor = URLMLPPredictor()
    result = predictor.predict(test_url)
    import json

    print(json.dumps(result, indent=2))
