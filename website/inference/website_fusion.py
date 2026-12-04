"""
website_fusion.py

Orchestration layer for the complete Website Module pipeline:

    User URL -> [URL Feature Model, Screenshot Model] -> Website Fusion
    Module -> Final Prediction + Confidence -> (forwarded to HAEG)

This is the top-level entry point the Flask backend's POST /api/website
route will eventually call. It runs both underlying models and combines
them via website.models.fusion_module.fuse_predictions.

Per the project's error-handling requirements, if the Screenshot Model
cannot produce a result (headless browser failure, unreachable host,
timeout), the pipeline does NOT crash — it gracefully falls back to a
URL-model-only prediction and records why the screenshot was unavailable.
"""

import json
import os
import sys
from typing import Any, Dict

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Insert the PARENT of EMDTS/ (not EMDTS/ itself) onto sys.path, and import
# everything as "EMDTS.<pkg>...". This is deliberate: EMDTS/email/ would
# otherwise shadow Python's standard library `email` module the moment
# EMDTS/ is on sys.path, breaking anything (ours or a dependency's) that
# does `import email` for the rest of the process.
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.website.inference.screenshot_inference import ScreenshotModelPredictor  # noqa: E402
from EMDTS.website.inference.url_mlp_inference import URLMLPPredictor  # noqa: E402
from EMDTS.website.models.fusion_module import fuse_predictions  # noqa: E402
from EMDTS.website.preprocessing.screenshot_capture import ScreenshotCaptureError  # noqa: E402


class WebsiteModulePipeline:
    """
    Loads the URL Feature Model unconditionally. Loads the Screenshot
    Model too, but only if its artifacts exist — this lets the pipeline
    still function (URL-only) even before the Screenshot Model has been
    trained (e.g. Phase 1 partially complete, or ablation Configuration A).
    """

    def __init__(self):
        self.url_predictor = URLMLPPredictor()

        try:
            self.screenshot_predictor: Any = ScreenshotModelPredictor()
        except FileNotFoundError:
            self.screenshot_predictor = None

    def analyze(self, url: str, use_screenshot: bool = True, keep_screenshot: bool = False) -> Dict[str, Any]:
        """
        Run the full Website Module pipeline on a single URL.

        Args:
            url: The website URL to analyze.
            use_screenshot: Set False to force URL-only analysis (e.g. for
                ablation Configuration A, or if the caller wants faster
                responses without the screenshot capture round-trip).
            keep_screenshot: Passed straight through to
                ScreenshotModelPredictor.predict() — when True, the
                captured screenshot survives (its path is surfaced at the
                TOP level of this method's return value as
                "screenshot_path", not buried in nested evidence, so a
                caller like feedback.repository.record_case() can find it
                without knowing the Website Module's internal evidence
                shape) and the caller becomes responsible for eventually
                deleting it. Defaults to False — the exact prior behavior
                (always captured, always deleted) — so every existing
                caller is unaffected.

        Returns:
            The Website Fusion Module's structured output (see
            website.models.fusion_module.fuse_predictions), which nests
            the full URL model and Screenshot model outputs under
            evidence — everything needed downstream by HAEG. Also
            includes "screenshot_path" at the top level when
            keep_screenshot=True and capture succeeded, else that key is
            absent (not present, not None — absent, so a plain
            .get("screenshot_path") check is enough for callers).
        """
        url_output = self.url_predictor.predict(url)

        screenshot_output = None
        screenshot_path = None
        if use_screenshot and self.screenshot_predictor is not None:
            try:
                screenshot_output = self.screenshot_predictor.predict(url, keep_screenshot=keep_screenshot)
                screenshot_path = screenshot_output.get("evidence", {}).get("screenshot_path")
            except ScreenshotCaptureError as exc:
                # Graceful degradation: log why, proceed URL-only.
                print(
                    f"WARNING: Screenshot capture failed for {url!r}, "
                    f"falling back to URL-model-only prediction. Reason: {exc}",
                    file=sys.stderr,
                )
                screenshot_output = None

        result = fuse_predictions(url_output, screenshot_output)
        if screenshot_path is not None:
            result["screenshot_path"] = screenshot_path
        return result


if __name__ == "__main__":
    test_url = sys.argv[1] if len(sys.argv) > 1 else "https://example.com"
    pipeline = WebsiteModulePipeline()
    result = pipeline.analyze(test_url)
    print(json.dumps(result, indent=2))
