"""
level2_builder.py

Builds Level 2 (Cross-Modal Evidence) relationships, per HAEG's spec:
"combines modality graphs, identifies supporting/contradictory
evidence, shared indicators, confidence relationships."

Level 2 does NOT rebuild the Level 1 graphs — it takes the already-built
Level 1 graphs (one per AVAILABLE modality — Level 2 naturally handles
however many of the four modalities are actually present, from 2 up to
all 4; with fewer than 2, there's nothing cross-modal to compute) and
adds relationship edges BETWEEN their root nodes:

    supports     - two modalities agree (both lean toward the risky
                   class, or both lean toward the safe class)
    contradicts  - two modalities disagree
    correlated_with - both modalities show comparably high (or
                   comparably low) confidence — a weaker, still useful
                   "these two agree on how SURE they are" signal,
                   independent of whether they agree on WHAT they
                   predicted

Every modality has its own label vocabulary (Website/Email:
Legitimate/Phishing; Document: Safe/Malicious; Voice: Real/Fake) — so
"agreement" here means "both predicted the RISKY class" or "both
predicted the SAFE class", not identical label strings. This mapping is
verified explicitly per modality below (not assumed), the same
discipline used when this exact labeling-direction issue was found to
be a real, non-obvious bug while building EMDTS_Unified.

"Shared indicators" (per spec) — deeper cross-modal FEATURE-level
matching (e.g. a URL mentioned in an email body matching the Website
module's own analyzed URL) is a natural future extension, not attempted
here: the four modalities' evidence types are different enough (URL
lexical features vs. text chunks vs. acoustic windows) that a
general-purpose semantic matcher is a substantial piece of work on its
own, not a natural fit for this first pass at Level 2. This is flagged
explicitly, not silently skipped.
"""

from typing import Dict, List

from EMDTS.haeg.graph_schema import EvidenceEdge, EvidenceGraph

# Per modality, which of its own prediction label strings counts as
# "the risky one" — verified against each module's actual CLASS_NAMES/
# label vocabulary, not assumed to follow a single universal convention.
RISKY_LABELS = {
    "website": "Phishing",
    "email": "Phishing",
    "document": "Malicious",
    "voice": "Fake",
}

# Confidence values within this distance of each other count as
# "comparably high/low" for the correlated_with relationship — a
# deliberately simple, documented threshold rather than a tuned value
# (matching this project's established pattern of starting with a
# reproducible baseline before any data-driven refinement).
CONFIDENCE_CORRELATION_THRESHOLD = 0.15


def is_risky(modality: str, prediction: str) -> bool:
    """Public: also used by level3_builder.py, which needs the same
    per-modality risky-label check when computing the overall trust
    aggregate."""
    risky_label = RISKY_LABELS.get(modality)
    if risky_label is None:
        raise ValueError(f"Unknown modality {modality!r} — no risky-label mapping defined.")
    return prediction == risky_label


def build_cross_modal_relationships(level1_graphs: Dict[str, EvidenceGraph]) -> List[EvidenceEdge]:
    """
    Compare every pair of available modalities' Level 1 graphs and
    produce the Level 2 relationship edges between their root nodes.

    Args:
        level1_graphs: {"website": EvidenceGraph, "email": EvidenceGraph, ...}
            — only the modalities that are actually available for this
            analysis; any subset of the four is fine (fewer than 2
            produces no edges, since there's nothing to compare).

    Returns:
        A list of EvidenceEdge objects, each connecting two modalities'
        root nodes with relationship "supports", "contradicts", or
        "correlated_with". A pair can have MULTIPLE edges between them
        (e.g. both "contradicts" on prediction AND "correlated_with" on
        confidence level are independent facts, not mutually exclusive).
    """
    modalities = sorted(level1_graphs.keys())
    edges = []

    for i in range(len(modalities)):
        for j in range(i + 1, len(modalities)):
            mod_a, mod_b = modalities[i], modalities[j]
            graph_a, graph_b = level1_graphs[mod_a], level1_graphs[mod_b]

            pred_a = graph_a.get_node(f"{mod_a}_prediction")
            pred_b = graph_b.get_node(f"{mod_b}_prediction")
            conf_a = graph_a.get_node(f"{mod_a}_confidence")
            conf_b = graph_b.get_node(f"{mod_b}_confidence")

            risky_a = is_risky(mod_a, pred_a.value)
            risky_b = is_risky(mod_b, pred_b.value)

            agreement_weight = min(conf_a.value, conf_b.value)  # weaker of the two confidences
            if risky_a == risky_b:
                edges.append(EvidenceEdge(f"{mod_a}_root", f"{mod_b}_root", "supports", weight=round(agreement_weight, 6)))
            else:
                edges.append(EvidenceEdge(f"{mod_a}_root", f"{mod_b}_root", "contradicts", weight=round(agreement_weight, 6)))

            confidence_gap = abs(conf_a.value - conf_b.value)
            if confidence_gap <= CONFIDENCE_CORRELATION_THRESHOLD:
                edges.append(EvidenceEdge(
                    f"{mod_a}_root", f"{mod_b}_root", "correlated_with",
                    weight=round(1.0 - confidence_gap, 6),
                ))

    return edges
