"""
level3_builder.py

Builds the Level 3 (Unified Trust Graph), per HAEG's spec: "single
graph combining all modalities into Overall Trust with supporting/
contradictory evidence." Confidence scores propagate upward through the
hierarchy from individual evidence nodes to modality-level to Overall
Trust, per spec — this module implements that final propagation step.

IMPORTANT — scope boundary vs. the (separate, later) Trust Score
Generator phase: per spec, HAEG "does not classify or modify
predictions," and the Trust Score Generator is an explicitly SEPARATE
phase that "derives an overall trust score (e.g. 0-100)... methodology
will be finalized during implementation." The aggregate confidence
computed here is a simple, documented placeholder (an
availability-weighted average of the participating modalities' own
confidences, all kept in the existing [0,1] scale that every module
already outputs) — it satisfies HAEG's own explicit requirement to
propagate confidence upward, but is NOT the final 0-100 trust score;
that scaling/refinement belongs to the Trust Score Generator phase,
which HAEG's output feeds into.
"""

from typing import Dict, List

from EMDTS.haeg.graph_schema import EvidenceEdge, EvidenceGraph, EvidenceNode
from EMDTS.haeg.level2_builder import is_risky


def build_unified_trust_graph(
    level1_graphs: Dict[str, EvidenceGraph],
    level2_edges: List[EvidenceEdge],
) -> EvidenceGraph:
    """
    Build the Level 3 Unified Trust Graph from the available modalities'
    Level 1 graphs and the Level 2 relationships already computed
    between them.

    Args:
        level1_graphs: {"website": EvidenceGraph, ...} — same dict
            passed to level2_builder.build_cross_modal_relationships.
        level2_edges: the list returned by
            level2_builder.build_cross_modal_relationships (same
            level1_graphs) — carried into this graph as-is, so a
            consumer reading ONLY the Level 3 graph still sees the
            cross-modal supports/contradicts/correlated_with structure,
            not just each modality in isolation.

    Returns:
        The Level 3 EvidenceGraph, root_id="overall_trust_root".
    """
    g = EvidenceGraph(root_id="overall_trust_root", level=3, graph_name="Unified Trust Graph")
    g.add_node(EvidenceNode("overall_trust_root", "overall_trust_root", "Overall Trust"))

    weighted_risk_sum = 0.0
    total_weight = 0.0

    for modality, graph in level1_graphs.items():
        modality_root_id = f"{modality}_root"

        # Merge this modality's ENTIRE Level 1 subgraph into Level 3 —
        # every feature/chunk/window/aggregate node, not just the root
        # + prediction + confidence. This used to be a deliberate
        # exclusion (see this module's git history / earlier revision)
        # on the reasoning that Level 3 shouldn't duplicate Level 1's
        # detail. That traded away exactly the thing Level 3 is FOR:
        # showing why the overall verdict is what it is without making
        # someone cross-reference a separate Level 1 image. Every Level
        # 1 node_id is already modality-prefixed (website_url_feature_*,
        # email_chunk_0_feature_*, voice_window_0_feature_*, ...), so
        # merging four modalities' graphs into one never collides.
        for node in graph.nodes():
            g.add_node(node)
        for edge in graph.edges():
            g.add_edge(edge)

        g.add_edge(EvidenceEdge(modality_root_id, "overall_trust_root", "belongs_to"))

        pred_node = graph.get_node(f"{modality}_prediction")
        conf_node = graph.get_node(f"{modality}_confidence")

        risky = is_risky(modality, pred_node.value)
        risk_contribution = conf_node.value if risky else (1.0 - conf_node.value)
        weighted_risk_sum += risk_contribution
        total_weight += 1.0

    # Carry Level 2's cross-modal relationships into this graph too, so
    # a consumer reading only Level 3 still sees them.
    for edge in level2_edges:
        g.add_edge(edge)

    overall_risk_probability = (weighted_risk_sum / total_weight) if total_weight > 0 else None
    # Label kept short per graph_schema.EvidenceNode's own contract
    # ("short human-readable name... for eventual LLM/UI consumption") —
    # the full "why this is provisional" reasoning belongs in this
    # module's docstring above, not in a rendered node label long enough
    # to overflow any diagram it's drawn on.
    overall_trust_id = "overall_trust_confidence"
    g.add_node(EvidenceNode(
        overall_trust_id, "aggregate",
        "Overall Trust (provisional)",
        value=round(overall_risk_probability, 6) if overall_risk_probability is not None else None,
    ))
    g.add_edge(EvidenceEdge(overall_trust_id, "overall_trust_root", "belongs_to"))
    for modality in level1_graphs:
        g.add_edge(EvidenceEdge(overall_trust_id, f"{modality}_confidence", "derived_from"))

    overall_prediction_id = "overall_prediction"
    overall_prediction_value = (
        "Risk" if (overall_risk_probability is not None and overall_risk_probability >= 0.5) else "Trustworthy"
    )
    g.add_node(EvidenceNode(
        overall_prediction_id, "prediction", f"Overall: {overall_prediction_value}",
        value=overall_prediction_value,
    ))
    g.add_edge(EvidenceEdge(overall_prediction_id, overall_trust_id, "derived_from"))
    g.add_edge(EvidenceEdge(overall_prediction_id, "overall_trust_root", "generated_by"))

    g.validate()
    return g
