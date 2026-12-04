"""
fusion_module.py

Core fusion logic for the Website Fusion Module — combines the URL
Feature Model's and Screenshot Model's structured outputs into one final
prediction + confidence.

Per spec: "The baseline implementation should use a simple weighted
fusion (or another straightforward confidence-based fusion)... to
establish a strong, reproducible baseline before considering more
sophisticated fusion techniques." That's what's implemented here — a
confidence-weighted average of each model's P(phishing), nothing more
sophisticated. The ablation study (website/evaluation/ablation_study.py)
is what determines whether this baseline should evolve.

This module is a pure function over already-computed model outputs — it
does not run inference itself (see website/inference/website_fusion.py
for the orchestration layer that calls both models and handles the case
where the Screenshot Model is unavailable).
"""

import sys
import os
from typing import Any, Dict, Optional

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
    FUSION_SCREENSHOT_MODEL_WEIGHT,
    FUSION_URL_MODEL_WEIGHT,
    MODEL_NAME_FUSION,
)
from EMDTS.common.structured_output import build_model_output  # noqa: E402


def fuse_predictions(
    url_output: Dict[str, Any],
    screenshot_output: Optional[Dict[str, Any]] = None,
    url_weight: float = FUSION_URL_MODEL_WEIGHT,
    screenshot_weight: float = FUSION_SCREENSHOT_MODEL_WEIGHT,
) -> Dict[str, Any]:
    """
    Combine the URL Feature Model's and Screenshot Model's structured
    outputs (as produced by url_mlp_inference.URLMLPPredictor.predict and
    screenshot_inference.ScreenshotModelPredictor.predict) into a single
    fused prediction, via a confidence-weighted average of each model's
    P(phishing).

    Args:
        url_output: Structured output from the URL Feature Model. Must
            contain evidence["phishing_probability"].
        screenshot_output: Structured output from the Screenshot Model,
            or None if the screenshot could not be captured (e.g.
            ScreenshotCaptureError was raised upstream). When None, the
            fusion degrades gracefully to URL-model-only (full weight on
            the URL model), per the project's error-handling requirements
            — the Website Module must never crash just because the
            experimental Screenshot Model was unavailable.
        url_weight: Weight given to the URL model's phishing probability.
        screenshot_weight: Weight given to the Screenshot model's phishing
            probability. Ignored (URL model gets full weight) if
            screenshot_output is None.

    Returns:
        A structured output dict matching the canonical EMDTS schema,
        with evidence containing both underlying models' full outputs
        plus the fusion weights actually used — everything HAEG needs to
        build the Level 1 Website evidence graph.

    Raises:
        ValueError: if url_output is missing evidence["phishing_probability"],
            or (when screenshot_output is provided) if it is too.
    """
    url_phishing_prob = url_output.get("evidence", {}).get("phishing_probability")
    if url_phishing_prob is None:
        raise ValueError(
            "url_output.evidence.phishing_probability is required for fusion "
            "but was missing or None."
        )

    if screenshot_output is None:
        # Screenshot Model unavailable (capture failure, or ablation
        # Configuration A: URL-only) — fall back to URL model alone.
        fused_probability = url_phishing_prob
        effective_url_weight, effective_screenshot_weight = 1.0, 0.0
        screenshot_evidence = None
    else:
        screenshot_phishing_prob = screenshot_output.get("evidence", {}).get(
            "phishing_probability"
        )
        if screenshot_phishing_prob is None:
            raise ValueError(
                "screenshot_output.evidence.phishing_probability is required "
                "for fusion but was missing or None."
            )

        total_weight = url_weight + screenshot_weight
        if total_weight <= 0:
            raise ValueError("url_weight + screenshot_weight must be > 0.")
        effective_url_weight = url_weight / total_weight
        effective_screenshot_weight = screenshot_weight / total_weight

        fused_probability = (
            effective_url_weight * url_phishing_prob
            + effective_screenshot_weight * screenshot_phishing_prob
        )
        screenshot_evidence = screenshot_output

    predicted_label = "Phishing" if fused_probability >= 0.5 else "Legitimate"
    confidence = fused_probability if fused_probability >= 0.5 else 1.0 - fused_probability

    evidence = {
        "fused_phishing_probability": round(fused_probability, 6),
        "url_model_weight": round(effective_url_weight, 6),
        "screenshot_model_weight": round(effective_screenshot_weight, 6),
        "url_model_output": url_output,
        "screenshot_model_output": screenshot_evidence,
    }

    return build_model_output(
        model_name=MODEL_NAME_FUSION,
        prediction=predicted_label,
        confidence=confidence,
        evidence=evidence,
    )
