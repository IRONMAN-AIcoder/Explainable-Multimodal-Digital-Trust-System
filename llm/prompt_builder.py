"""
llm/prompt_builder.py

Converts HAEG's Level 3 graph into a clean, structured evidence digest
for the LLM prompt — a plain-text, per-modality summary of exactly
what HAEG computed, not the raw graph JSON verbatim.

Deliberately NOT a raw JSON dump: the graph's node_id/edge/relationship
scaffolding exists for graph construction and rendering, not for an
LLM to read — dumping it verbatim would burn tokens on structural
noise (IDs, type tags) the model doesn't need, and risks it treating
graph mechanics as content worth mentioning. This walks the SAME
Level 3 graph the visualizations are built from (see
haeg/visualize_graph.py) and extracts only the human-meaningful part:
labels and values, organized by modality, with each chunk/window's own
evidence grouped under it.

Works generically off node_type/modality/relationship fields (the same
approach visualize_graph.py's tier computation uses) rather than
hardcoding each modality's exact node_id strings — so this doesn't
need updating if level1_builder.py's internals ever change, as long as
the node_type/modality/relationship contract in graph_schema.py holds.
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional

_MODALITY_ORDER = ["website", "email", "document", "voice"]
_CROSS_MODAL_RELATIONSHIPS = {"supports", "contradicts", "correlated_with"}

# How to describe a "feature" node's value in prose depends on what
# that number actually IS, and that differs by modality — not
# something inferable from node_type alone (every feature node shares
# node_type "feature" regardless). Email/Document's feature values are
# genuine occlusion deltas (how much removing that word/segment moved
# the prediction — a real causal "impact"). Website's URL features and
# Voice's acoustic (MFCC/Chroma/ZCR) features are the model's raw
# INPUT values, not deltas — mislabeling a raw MFCC coefficient like
# "-266.754" as an "impact on this score" would hand the LLM a false
# causal reading of a number that's actually just a measurement.
_FEATURE_VALUE_DESCRIPTION = {
    "website": "measured value",
    "email": "impact on this chunk's score if this word were removed",
    "document": "impact on this chunk's score if this segment were removed",
    "voice": "measured value",
}


def _fmt(value: Any) -> str:
    """Formats a node/edge value for the prompt — 3 decimal places for
    floats (matches every rendered graph's own convention), else str()."""
    if value is None:
        return "unknown"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


# Modalities whose "feature" values are genuine occlusion deltas
# (Email/Document — see _FEATURE_VALUE_DESCRIPTION above), where the
# SIGN carries real causal meaning: positive = pushes toward the
# flagged verdict, negative = pushes away from it.
_DIRECTIONAL_MODALITIES = {"email", "document"}


def _feature_value_text(modality: str, value: Any) -> str:
    """
    For Email/Document specifically, spells the direction out in plain
    words right next to the number, instead of handing the LLM a bare
    signed float and trusting it to correctly interpret the sign every
    time. This is a real, confirmed failure mode, not a hypothetical
    one: the exact same evidence (a segment with impact -0.944 —
    removing it RAISED the malicious score, i.e. it was pushing AWAY
    from "Malicious") was correctly described as pushing away from the
    verdict in one real run, then incorrectly described as pushing
    TOWARD it in a later run against the identical data. Tightening the
    system instruction earlier reduced how often this happens; it
    didn't make it structurally impossible, because the model still
    had to correctly reason about a raw negative number to get it
    right. Pre-computing the direction as words removes that reasoning
    step entirely — the model only has to relay a phrase, not interpret
    a sign, which is a more reliable thing to ask an LLM to do
    consistently across a whole response.
    """
    if modality not in _DIRECTIONAL_MODALITIES or not isinstance(value, (int, float)):
        return _fmt(value)
    if value > 0:
        direction = "PUSHES TOWARD the flagged/risky verdict"
    elif value < 0:
        direction = "PUSHES AWAY from the flagged/risky verdict, toward safe/legitimate"
    else:
        direction = "had NO measurable effect on the verdict"
    return f"{_fmt(value)} ({direction})"


def _derived_from_children(edges: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Maps a node_id -> the list of node_ids it's derived_from (its
    'ingredients'), from Level 3's edge list. Used to group each
    chunk/window's own occlusion/acoustic features underneath it,
    rather than listing every feature as one flat, unordered bag with
    no indication of which chunk it came from."""
    children = defaultdict(list)
    for edge in edges:
        if edge["relationship"] == "derived_from":
            children[edge["source"]].append(edge["target"])
    return children


def _modality_section(
    modality: str,
    nodes: List[Dict[str, Any]],
    nodes_by_id: Dict[str, Dict[str, Any]],
    children_of: Dict[str, List[str]],
) -> str:
    by_type = defaultdict(list)
    for n in nodes:
        by_type[n["node_type"]].append(n)

    feature_value_desc = _FEATURE_VALUE_DESCRIPTION[modality]
    lines = [f"=== {modality.upper()} MODULE ==="]

    for pred in by_type.get("prediction", []):
        lines.append(f"Prediction: {_fmt(pred['value'])}")
    for conf in by_type.get("confidence", []):
        lines.append(f"Confidence: {_fmt(conf['value'])}")

    for agg in by_type.get("aggregate", []):
        lines.append(f"- {agg['label']}: {_fmt(agg['value'])}")

    # Chunk/window sub-evidence, each with its own derived features
    # grouped directly underneath it (Email/Document/Voice).
    covered_feature_ids = set()
    for sub in by_type.get("sub_evidence", []):
        lines.append(f"- {sub['label']} (own score: {_fmt(sub['value'])}):")
        for child_id in children_of.get(sub["node_id"], []):
            child = nodes_by_id.get(child_id)
            if child and child["node_type"] == "feature":
                lines.append(f"    * \"{child['label']}\" ({feature_value_desc}: {_feature_value_text(modality, child['value'])})")
                covered_feature_ids.add(child_id)

    # Any remaining features NOT grouped under a chunk/window above —
    # this is how Website's flat URL-feature list (no chunks/windows
    # involved at all) still gets included.
    flat_features = [f for f in by_type.get("feature", []) if f["node_id"] not in covered_feature_ids]
    if flat_features:
        lines.append("- Input features:")
        for feat in flat_features:
            lines.append(f"    * {feat['label']} ({feature_value_desc}): {_feature_value_text(modality, feat['value'])}")

    return "\n".join(lines)


def build_evidence_digest(haeg_result: Dict[str, Any], trust_score_result: Optional[Dict[str, Any]] = None) -> str:
    """
    Args:
        haeg_result: the dict returned by haeg.haeg_pipeline.build_haeg()
            — must contain "level3" (a graph dict with "nodes"/"edges")
            and "available_modalities".
        trust_score_result: the dict returned by
            trust_score.trust_score_generator.generate_trust_score(),
            if the Trust Score Generator has been run for this
            analysis. When given, the OVERALL section reports this
            REAL, final trust score (tagged [FINAL] — with its
            methodology and, explicitly either way, whether a
            contradiction penalty was applied) instead of HAEG's own
            provisional placeholder aggregate (tagged [PROVISIONAL]).
            The bracketed tag is internal-only signaling for the LLM
            (see configs/llm_config.py's SYSTEM_INSTRUCTION, which
            explicitly tells it never to quote or repeat the tag, or
            the words "provisional"/"final" themselves, in its own
            output — a real, confirmed case of the LLM echoing an
            earlier, more quotable phrasing verbatim into a person-
            facing explanation is why this is phrased as a terse
            bracketed tag now rather than a natural sentence). When
            omitted, falls back to the provisional placeholder so
            existing callers keep working unchanged.

    Returns:
        A plain-text evidence digest, organized as one section per
        available modality (prediction, confidence, aggregates, and
        chunk/window/feature evidence), an OVERALL section (the real
        trust score when given, else the provisional reading + overall
        verdict), and a CROSS-MODAL RELATIONSHIPS section for any
        supports/contradicts/correlated_with edges Level 2 found
        between modalities.
    """
    level3 = haeg_result["level3"]
    available = haeg_result["available_modalities"]
    nodes = level3["nodes"]
    edges = level3["edges"]

    nodes_by_id = {n["node_id"]: n for n in nodes}
    children_of = _derived_from_children(edges)
    nodes_by_modality = defaultdict(list)
    for n in nodes:
        nodes_by_modality[n["modality"]].append(n)

    sections = []
    for modality in _MODALITY_ORDER:
        if modality not in available:
            continue
        sections.append(_modality_section(modality, nodes_by_modality[modality], nodes_by_id, children_of))

    # OVERALL — the real, final trust score (tagged [FINAL]) when
    # Trust Score Generator has been run for this analysis; otherwise
    # HAEG's own placeholder aggregate (tagged [PROVISIONAL]).
    overall_lines = ["=== OVERALL (all modalities combined) ==="]
    for n in nodes_by_modality[None]:
        if n["node_type"] == "prediction":
            overall_lines.append(f"Overall verdict: {_fmt(n['value'])}")

    if trust_score_result is not None:
        overall_lines.append(
            f"[internal reference only, never state in output: trust score "
            f"{trust_score_result['trust_score']:.2f} out of {trust_score_result['scale']:.0f} "
            f"(100 = fully trustworthy, 0 = fully untrustworthy)]. [FINAL]"
        )
        overall_lines.append(f"Methodology: {trust_score_result['methodology']}")
        if trust_score_result["contradicting_pairs"]:
            overall_lines.append(
                "[INTERNAL SCORING NOTE — for your own understanding only, never for "
                "your output: the score above was reduced because the modality pair(s) "
                "below actively disagreed. In your own explanation, describe ONLY the "
                "disagreement itself — what each side actually found — as the reason. "
                "Never use the word 'penalty', never state 'points', and never quote "
                "the numeric reduction amount shown below; that number is internal "
                "scoring detail a non-technical reader has no reason to see.]"
            )
            for pair in trust_score_result["contradicting_pairs"]:
                overall_lines.append(
                    f"    * {pair['modality_a']} vs {pair['modality_b']} actively "
                    f"contradicted each other (internal reduction weight, not for "
                    f"output: {pair['penalty_points']:.1f})"
                )
        else:
            # Stated explicitly, not just omitted — a low trust score
            # with NO explanation of whether a contradiction penalty
            # applied left room for exactly the wrong inference (a
            # real, confirmed case: Gemini once claimed a low score
            # was "reduced because modalities disagreed" when the
            # actual cause was the opposite — unanimous agreement that
            # the input was risky, with zero contradiction penalty).
            # The methodology line above always describes the penalty
            # MECHANISM regardless of whether it fired this run, so
            # this line has to explicitly rule it out when it didn't,
            # rather than leaving that to be inferred from a low number.
            overall_lines.append(
                "No modalities contradicted each other in this analysis — the trust "
                "score above reflects only each modality's own confidence, nothing else."
            )
    else:
        for n in nodes_by_modality[None]:
            if n["node_type"] == "aggregate":
                overall_lines.append(
                    f"[internal reference only, never state in output: overall trust reading "
                    f"{_fmt(n['value'])} (0 = fully trustworthy, 1 = fully risky)]. [PROVISIONAL]"
                )
    sections.append("\n".join(overall_lines))

    cross_edges = [e for e in edges if e["relationship"] in _CROSS_MODAL_RELATIONSHIPS]
    if cross_edges:
        cross_lines = ["=== CROSS-MODAL RELATIONSHIPS ==="]
        for e in cross_edges:
            src_label = nodes_by_id.get(e["source"], {}).get("label", e["source"])
            tgt_label = nodes_by_id.get(e["target"], {}).get("label", e["target"])
            weight_note = f" (strength: {_fmt(e['weight'])})" if e.get("weight") is not None else ""
            cross_lines.append(f"- {src_label} {e['relationship'].upper()} {tgt_label}{weight_note}")
        sections.append("\n".join(cross_lines))

    return "\n\n".join(sections)


def _case_input_description(case: Dict[str, Any], modality: str) -> Optional[str]:
    """What was actually analyzed for one modality in one case — same
    small set of raw columns feedback.repository.record_case() always
    stores, used here instead of importing anything from the webapp
    (this module has no business depending on it) to keep this
    entirely self-contained."""
    if modality == "website":
        return case.get("website_url")
    if modality == "email":
        return case.get("email_subject") or "(no subject)"
    if modality == "document" and case.get("document_path"):
        import os
        return os.path.basename(case["document_path"])
    if modality == "voice" and case.get("audio_path"):
        import os
        return os.path.basename(case["audio_path"])
    return None


def build_family_digest(primary_case: Dict[str, Any], linked_cases: List[Dict[str, Any]]) -> str:
    """
    A plain-text digest for ExplanationEngine.combine_family() — NOT
    HAEG evidence like build_evidence_digest() above. This describes
    the primary case and every case linked to it (see extract_
    artifacts.py's embedded_urls/embedded_documents/embedded_voice and
    artifact_extraction/process_embedded_documents.py) at the level of
    what's ALREADY been decided and ALREADY been explained for each
    one: its modality (or modalities, when paired), verdict,
    confidence, and its own already-written per-modality explanation
    text — reusing that existing prose rather than re-deriving
    anything from raw evidence a second time, since it's already gone
    through the real evidence-digest -> LLM pipeline once and is
    trustworthy as-is. Generic across whichever modalities are
    actually present — never assumes document+website specifically.

    Args:
        primary_case, linked_cases: dicts from feedback.repository.
            get_case() — each with .haeg_json, .trust_score_json (may
            be None), .explanation_json (may be None), .overall_
            verdict, .overall_trust_score, and the raw website_url/
            email_subject/document_path/audio_path columns.

    Returns:
        A plain-text digest, one section per case (PRIMARY first, then
        each linked one), each listing its modalities with prediction/
        confidence/input/explanation, plus its own overall verdict and
        trust score.
    """

    def _case_section(case: Dict[str, Any], heading: str, skip_modality: Optional[str] = None) -> str:
        lines = [heading]
        # overall_trust_score is None for a case recorded without a trust
        # score (record_case()'s own documented, intentional fallback —
        # see feedback/test_feedback_repository.py's --haeg-json CLI) —
        # omit the bracketed note entirely rather than crashing on
        # ":.1f" formatting a NoneType, the same way this function
        # already omits per-modality lines it has nothing to say for.
        if case["overall_trust_score"] is not None:
            trust_score_note = (
                f" [internal reference only, never state in output: "
                f"trust score {case['overall_trust_score']:.1f}/100]"
            )
        else:
            trust_score_note = ""
        lines.append(f"Overall verdict: {case['overall_verdict']}{trust_score_note}")
        modalities = case["haeg_json"]["available_modalities"]
        breakdown = (case.get("trust_score_json") or {}).get("modality_breakdown", {})
        explanations = case.get("explanation_json") or {}
        for modality in modalities:
            if modality == skip_modality:
                continue
            mb = breakdown.get(modality)
            input_desc = _case_input_description(case, modality)
            line = f"- {modality.capitalize()}"
            if mb:
                line += f": {mb['prediction']} ({mb['confidence']:.1%} confidence)"
            if input_desc:
                line += f". Input: {input_desc}"
            lines.append(line)
            explanation = explanations.get(f"{modality}_explanation")
            if explanation:
                lines.append(f"  Already-written explanation: {explanation}")
        return "\n".join(lines)

    sections = [_case_section(primary_case, f"=== PRIMARY ANALYSIS (case #{primary_case['case_id']}) ===")]
    for linked in linked_cases:
        # A modality this case shares with the primary (the same
        # document/email it was paired with at analysis time — see
        # process_embedded_documents.py) is skipped here entirely,
        # same reasoning as the results page: it's already fully
        # described in the PRIMARY section above, so repeating its
        # prediction/confidence/explanation here would just hand the
        # LLM redundant material to (hopefully) notice and ignore,
        # rather than structurally never showing it twice to begin with.
        paired_with = linked["haeg_json"].get("_paired_with")
        sections.append(_case_section(
            linked, f"=== ALSO FOUND INSIDE THE PRIMARY INPUT (case #{linked['case_id']}) ===", skip_modality=paired_with
        ))

    return "\n\n".join(sections)
