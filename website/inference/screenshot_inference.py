"""
screenshot_inference.py

Inference pipeline for the Website Screenshot Model (MobileNetV2).

Pipeline: User URL -> capture screenshot (headless browser) -> preprocess
-> predict -> generate confidence -> return structured output -> delete
temporary screenshot.

Separate from training code, per project spec. Will eventually be called
alongside url_mlp_inference.py by the Website Fusion Module.
"""

import json
import os
import sys
from typing import Any, Dict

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
    MODEL_NAME_SCREENSHOT,
    WEBSITE_SCREENSHOT_LABEL_MAP_PATH,
    WEBSITE_SCREENSHOT_MODEL_PATH,
)
from EMDTS.website.preprocessing.screenshot_capture import (  # noqa: E402
    ScreenshotCaptureError,
    capture_screenshot,
    capture_screenshot_to_file,
    delete_screenshot,
)
from EMDTS.website.preprocessing.screenshot_data_pipeline import (  # noqa: E402
    load_and_preprocess_single_image,
)
from EMDTS.common.structured_output import build_model_output  # noqa: E402


class ScreenshotModelPredictor:
    """
    Loads the trained Screenshot Model and its class label map once, then
    serves predictions for arbitrary URLs by capturing a fresh screenshot
    for each call.

    Raises FileNotFoundError at construction time if the model or label
    map has not been trained/saved yet.
    """

    def __init__(
        self,
        model_path: str = WEBSITE_SCREENSHOT_MODEL_PATH,
        label_map_path: str = WEBSITE_SCREENSHOT_LABEL_MAP_PATH,
    ):
        for path, name in [(model_path, "model"), (label_map_path, "label map")]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Required Screenshot Model {name} not found at {path}. "
                    f"Run website/training/train_screenshot_model.py first."
                )

        self.model = keras.models.load_model(model_path)
        with open(label_map_path) as f:
            self.class_names = json.load(f)["class_names"]

        classes_lower = [c.lower() for c in self.class_names]
        self._phishing_index = (
            classes_lower.index("phishing") if "phishing" in classes_lower else 1
        )

    def predict(self, url: str, keep_screenshot: bool = False) -> Dict[str, Any]:
        """
        Run the full Screenshot Model inference pipeline for a single URL:
        capture -> preprocess -> predict -> structured output.

        Args:
            url: URL to analyze (should include scheme, e.g. "https://...").
            keep_screenshot: When False (the default — unchanged from
                before this parameter existed), the temporary screenshot
                is always deleted before this method returns, exactly as
                always. When True, the screenshot is kept on disk instead
                — its path is returned in the output's
                evidence["screenshot_path"] — and the CALLER becomes
                responsible for eventually deleting it (via
                website.preprocessing.screenshot_capture.delete_screenshot),
                the same responsibility capture_screenshot_to_file's own
                docstring already assigns to a caller that opts out of the
                auto-deleting context manager. Exists specifically so a
                disputed-and-verified case can preserve its screenshot for
                retraining the Screenshot Model — see
                feedback/repository.py's record_case()/verify_feedback().
                Every existing caller is unaffected: this defaults to the
                exact prior behavior.

        Returns:
            A structured output dict matching the canonical EMDTS schema.

        Raises:
            ScreenshotCaptureError: if the screenshot cannot be captured
                (unreachable host, timeout, browser failure). The caller
                (e.g. the Website Fusion Module) is responsible for
                deciding how to proceed when this modality is unavailable
                (e.g. fall back to URL-model-only prediction).
        """
        screenshot_path_to_report = None
        if keep_screenshot:
            screenshot_path = capture_screenshot_to_file(url)
            try:
                image_array = load_and_preprocess_single_image(screenshot_path)
                raw_sigmoid_output = float(
                    self.model.predict(image_array, verbose=0)[0][0]
                )  # P(class index == 1), per Keras binary label convention
                screenshot_path_to_report = screenshot_path
            except Exception:
                # Inference itself failed — the kept screenshot is useless
                # without a prediction to go with it, so clean it up rather
                # than leaking a temp file nobody will ever reference.
                delete_screenshot(screenshot_path)
                raise
        else:
            with capture_screenshot(url) as screenshot_path:
                image_array = load_and_preprocess_single_image(screenshot_path)
                raw_sigmoid_output = float(
                    self.model.predict(image_array, verbose=0)[0][0]
                )  # P(class index == 1), per Keras binary label convention

        predicted_index = int(raw_sigmoid_output >= 0.5)
        predicted_label = self.class_names[predicted_index]

        # Confidence = the model's certainty in whichever class it
        # predicted (index-based, so this is correct regardless of which
        # class happens to be index 1).
        confidence = (
            raw_sigmoid_output if predicted_index == 1 else 1.0 - raw_sigmoid_output
        )

        # phishing_probability is a semantic quantity (P(phishing)), which
        # only equals raw_sigmoid_output if "phishing" happens to be class
        # index 1. Re-derive it correctly so evidence is accurate even if
        # the dataset's class folder naming/ordering differs.
        if self._phishing_index == 1:
            phishing_probability = raw_sigmoid_output
        elif self._phishing_index == 0:
            phishing_probability = 1.0 - raw_sigmoid_output
        else:
            phishing_probability = None  # no "phishing" class name found

        evidence = {
            "phishing_probability": (
                round(phishing_probability, 6) if phishing_probability is not None else None
            ),
            "class_names": self.class_names,
        }
        if screenshot_path_to_report is not None:
            evidence["screenshot_path"] = screenshot_path_to_report

        return build_model_output(
            model_name=MODEL_NAME_SCREENSHOT,
            prediction=str(predicted_label),
            confidence=confidence,
            evidence=evidence,
        )


if __name__ == "__main__":
    test_url = sys.argv[1] if len(sys.argv) > 1 else "https://example.com"
    predictor = ScreenshotModelPredictor()
    try:
        result = predictor.predict(test_url)
        print(json.dumps(result, indent=2))
    except ScreenshotCaptureError as exc:
        print(f"Screenshot capture failed: {exc}")
