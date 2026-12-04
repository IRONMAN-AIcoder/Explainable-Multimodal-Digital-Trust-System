"""
structured_output.py

Builds the standardized model output structure required across all of
EMDTS (see "Common Model Requirements" / "Output Format" in the project
spec). Every model in every modality must return predictions in this
exact shape so that HAEG can consume them uniformly.

Output schema:
{
    "model": str,
    "prediction": str,
    "confidence": float,   # 0.0 - 1.0
    "evidence": dict,      # raw supporting evidence, NOT natural language
    "timestamp": str       # ISO-8601 UTC
}
"""

from datetime import datetime, timezone
from typing import Any, Dict


def build_model_output(
    model_name: str,
    prediction: str,
    confidence: float,
    evidence: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Construct the standardized structured output returned by every EMDTS
    model. This output is what gets forwarded to HAEG.

    Args:
        model_name: Human-readable model identifier, e.g. "Website URL MLP".
        prediction: The predicted class label, e.g. "Phishing".
        confidence: Confidence score in [0.0, 1.0].
        evidence: Raw supporting evidence (extracted features, key
            patterns, etc.) — must NOT contain natural-language explanation
            text. Explanation generation is the LLM Explanation Engine's
            responsibility (Phase 6), not this module's.

    Returns:
        A dictionary matching the canonical EMDTS model output schema.

    Raises:
        ValueError: if confidence is outside the [0.0, 1.0] range.
    """
    if not (0.0 <= confidence <= 1.0):
        raise ValueError(f"confidence must be in [0.0, 1.0], got {confidence}")

    return {
        "model": model_name,
        "prediction": prediction,
        "confidence": round(float(confidence), 6),
        "evidence": evidence,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
