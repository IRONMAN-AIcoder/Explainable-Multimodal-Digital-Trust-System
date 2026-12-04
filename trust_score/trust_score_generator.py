"""
trust_score/trust_score_generator.py

The Trust Score Generator. Per spec: "Runs after HAEG graph
construction; derives an overall trust score (e.g. 0-100) from
combined evidence/confidence values per modality plus an overall
digital trust score; does not perform classification."

Methodology (user-confirmed — see configs/trust_score_config.py's
docstring for the full reasoning on why this and not modality-specific
weights or a learned model):
    1. Each available modality's own risk contribution — its
       confidence if it predicted the risky class, or (1 - confidence)
       if it predicted the safe class — averaged with EQUAL weight
       across whichever modalities are present.
    2. Rescaled to a 0-100 trust score (100 = fully trustworthy).
    3. A rule-based penalty subtracted for every pair of modalities
       Level 2 found to actively CONTRADICT each other, scaled by that
       edge's own weight (the weaker of the two disagreeing
       modalities' confidences), so confident disagreement costs more
       than uncertain disagreement, and multiple simultaneous
       disagreements stack rather than average away.

Reads generically from HAEG's Level 3 graph via node_type/modality
fields and the "contradicts" relationship — the same approach
llm/prompt_builder.py uses — rather than hardcoding node_id strings, so
this doesn't need updating if level1_builder.py's internals change.

This module deliberately does NOT rely on HAEG's own
"overall_trust_confidence" placeholder node (level3_builder.py's own
docstring flags that value as an explicit placeholder pending this
exact component) — it recomputes the base average independently from
each modality's raw prediction/confidence nodes, so it's a real,
self-contained implementation, not a wrapper around a placeholder.
"""

from datetime import datetime, timezone
from typing import Any, Dict

from EMDTS.configs import trust_score_config
from EMDTS.haeg.level2_builder import is_risky

_METHODOLOGY_DESCRIPTION = (
    "Equal-weighted average of each available modality's own risk contribution "
    "(its confidence when it predicted the risky class, or 1 minus its confidence "
    "when it predicted the safe class), rescaled to 0-100, minus a rule-based "
    "penalty for each pair of modalities that actively contradicted each other "
    "(scaled by how confident both sides were, per HAEG Level 2's contradicts edges)."
)


def generate_trust_score(haeg_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Args:
        haeg_result: the dict returned by haeg.haeg_pipeline.build_haeg()
            — must contain "level3" and "available_modalities".

    Returns:
        {
            "trust_score": float,            # 0-100, the final score
            "scale": 100.0,
            "base_trust_score": float,       # before the contradiction penalty
            "contradiction_penalty_points": float,
            "contradicting_pairs": [
                {"modality_a": str, "modality_b": str, "weight": float, "penalty_points": float}, ...
            ],
            "modality_breakdown": {
                "<modality>": {"prediction": str, "confidence": float, "risk_contribution": float}, ...
            },
            "available_modalities": [...],
            "methodology": str,   # human-readable description of exactly how this was computed
            "timestamp": ISO-8601 UTC string,
        }

    Raises:
        ValueError: if haeg_result has no available modalities (mirrors
            build_haeg()'s own "at least one modality required" check —
            there is nothing to average otherwise).
    """
    available = haeg_result["available_modalities"]
    if not available:
        raise ValueError("Cannot generate a trust score with zero available modalities.")

    level3 = haeg_result["level3"]
    nodes_by_id = {n["node_id"]: n for n in level3["nodes"]}
    edges = level3["edges"]

    modality_breakdown = {}
    risk_sum = 0.0
    for modality in available:
        pred_node = nodes_by_id.get(f"{modality}_prediction")
        conf_node = nodes_by_id.get(f"{modality}_confidence")
        if pred_node is None or conf_node is None:
            raise ValueError(
                f"HAEG Level 3 graph is missing prediction/confidence nodes for "
                f"modality {modality!r} — expected {modality}_prediction and "
                f"{modality}_confidence."
            )

        risky = is_risky(modality, pred_node["value"])
        confidence = conf_node["value"]
        risk_contribution = confidence if risky else (1.0 - confidence)
        risk_sum += risk_contribution

        modality_breakdown[modality] = {
            "prediction": pred_node["value"],
            "confidence": confidence,
            "risk_contribution": round(risk_contribution, 6),
        }

    base_risk_average = risk_sum / len(available)
    base_trust_score = trust_score_config.TRUST_SCORE_SCALE * (1.0 - base_risk_average)

    contradicting_pairs = []
    total_penalty = 0.0
    for edge in edges:
        if edge["relationship"] != "contradicts":
            continue
        weight = edge.get("weight") or 0.0
        penalty = weight * trust_score_config.MAX_CONTRADICTION_PENALTY_POINTS
        total_penalty += penalty
        contradicting_pairs.append({
            "modality_a": nodes_by_id.get(edge["source"], {}).get("label", edge["source"]),
            "modality_b": nodes_by_id.get(edge["target"], {}).get("label", edge["target"]),
            "weight": weight,
            "penalty_points": round(penalty, 2),
        })

    final_trust_score = base_trust_score - total_penalty
    final_trust_score = max(0.0, min(trust_score_config.TRUST_SCORE_SCALE, final_trust_score))

    return {
        "trust_score": round(final_trust_score, 2),
        "scale": trust_score_config.TRUST_SCORE_SCALE,
        "base_trust_score": round(base_trust_score, 2),
        "contradiction_penalty_points": round(total_penalty, 2),
        "contradicting_pairs": contradicting_pairs,
        "modality_breakdown": modality_breakdown,
        "available_modalities": available,
        "methodology": _METHODOLOGY_DESCRIPTION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
