"""
haeg_pipeline.py

The public entry point for HAEG (Hierarchical Adaptive Evidence Graph)
— Phase 5 of EMDTS. Takes whichever of the four modality modules'
structured outputs are actually available for a given analysis (any
subset, one to four) and builds the full 3-level hierarchy:

    Level 1: one independent evidence graph per available modality
    Level 2: cross-modal supports/contradicts/correlated_with edges
             between those modalities (skipped if fewer than 2 are
             available — nothing cross-modal to compute)
    Level 3: the Unified Trust Graph combining everything

Per spec, HAEG's output is "structured machine-readable data... not
natural language" — build() returns a plain JSON-serializable dict.
This is what Phase 6 (LLM Explanation Engine) will consume next; HAEG
itself never generates explanation text.

Graceful degradation: matches the project-wide requirement that the
system "should never crash" on missing input — any modality whose
structured output isn't provided is simply left out of the graph,
rather than raising. At least one modality is still required (there's
nothing to build a graph from otherwise).
"""

from typing import Any, Dict, Optional

from EMDTS.haeg.level1_builder import (
    build_document_evidence_graph,
    build_email_evidence_graph,
    build_voice_evidence_graph,
    build_website_evidence_graph,
)
from EMDTS.haeg.level2_builder import build_cross_modal_relationships
from EMDTS.haeg.level3_builder import build_unified_trust_graph

_LEVEL1_BUILDERS = {
    "website": build_website_evidence_graph,
    "email": build_email_evidence_graph,
    "document": build_document_evidence_graph,
    "voice": build_voice_evidence_graph,
}


def build_haeg(
    website_output: Optional[Dict[str, Any]] = None,
    email_output: Optional[Dict[str, Any]] = None,
    document_output: Optional[Dict[str, Any]] = None,
    voice_output: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build the complete 3-level HAEG structure from whichever modality
    outputs are provided.

    Args:
        website_output, email_output, document_output, voice_output:
            each is that modality's structured output — the standard
            {model, prediction, confidence, evidence, timestamp} dict
            produced by that module's own inference pipeline (e.g.
            website.inference.website_fusion.WebsiteModulePipeline.analyze(),
            email.inference.email_bilstm_inference.EmailBiLSTMPredictor.predict()).
            Leave as None for any modality that wasn't part of this
            particular analysis.

    Returns:
        {
            "level1": {"website": {...graph dict...}, "email": {...}, ...},
            "level2": [{...edge dict...}, ...],   # [] if <2 modalities available
            "level3": {...graph dict...},
            "available_modalities": ["email", "voice", ...],
        }
        Every graph dict matches EvidenceGraph.to_dict()'s structure.

    Raises:
        ValueError: if no modality output was provided at all (nothing
            to build a graph from).
    """
    raw_outputs = {
        "website": website_output, "email": email_output,
        "document": document_output, "voice": voice_output,
    }
    available = {m: out for m, out in raw_outputs.items() if out is not None}

    if not available:
        raise ValueError(
            "At least one modality's structured output is required to build HAEG — "
            "all four were None."
        )

    level1_graphs = {
        modality: _LEVEL1_BUILDERS[modality](output)
        for modality, output in available.items()
    }

    level2_edges = build_cross_modal_relationships(level1_graphs) if len(level1_graphs) >= 2 else []

    level3_graph = build_unified_trust_graph(level1_graphs, level2_edges)

    return {
        "level1": {modality: graph.to_dict() for modality, graph in level1_graphs.items()},
        "level2": [edge.to_dict() for edge in level2_edges],
        "level3": level3_graph.to_dict(),
        "available_modalities": sorted(available.keys()),
    }


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        print("Usage: python haeg_pipeline.py <url_to_analyze>")
        print("(smoke-tests HAEG end-to-end using a REAL Website-only prediction)")
        sys.exit(1)

    from EMDTS.website.inference.url_mlp_inference import URLMLPPredictor
    from EMDTS.website.models.fusion_module import fuse_predictions

    url_predictor = URLMLPPredictor()
    url_output = url_predictor.predict(sys.argv[1])
    website_output = fuse_predictions(url_output, screenshot_output=None)

    result = build_haeg(website_output=website_output)
    print(json.dumps(result, indent=2))
