"""
level1_builder.py

Builds Level 1 (Single-Modality Evidence) graphs, per HAEG's spec:
"one independent graph per modality (Website/Email/Document/Voice),
each with model-specific evidence nodes + confidence, no
cross-modality interaction."

Each builder takes that modality's structured output — the standard
{model, prediction, confidence, evidence, timestamp} dict every EMDTS
model produces (common/structured_output.py) — and turns its specific
evidence shape into a graph with one consistent pattern:

    sub-evidence nodes (features, or chunks, or windows —
    whichever this modality's evidence actually contains)
        -[belongs_to]-> modality root
    aggregate node(s) (the mean/max/fused probability)
        -[derived_from]-> sub-evidence nodes
        -[belongs_to]-> modality root
    prediction, confidence nodes
        -[derived_from]-> aggregate node(s)
        -[generated_by]-> modality root

Each modality's evidence dict uses DIFFERENT key names for its own
probability field (confirmed by reading the actual inference code, not
assumed) — fused_phishing_probability (Website), mean/max_phishing_
probability (Email), mean/max_malicious_probability (Document),
mean/max_fake_probability (Voice) — so each builder is written against
its own modality's real schema, not a shared generic parser.
"""

from typing import Any, Dict, Optional

from EMDTS.haeg.graph_schema import EvidenceEdge, EvidenceGraph, EvidenceNode


def build_website_evidence_graph(website_output: Dict[str, Any]) -> EvidenceGraph:
    """
    Build the Website Level 1 graph from website_fusion.fuse_predictions'
    output. Evidence schema (confirmed from website/models/fusion_module.py
    and website/inference/url_mlp_inference.py):
        evidence = {
            "fused_phishing_probability": float,
            "url_model_weight": float, "screenshot_model_weight": float,
            "url_model_output": {..., "evidence": {
                "hostname": str, "features": {<17 named features>},
                "phishing_probability": float,
            }},
            "screenshot_model_output": {..., "evidence": {
                "phishing_probability": float, "class_names": [...]
            }} or None,
        }
    """
    evidence = website_output["evidence"]
    g = EvidenceGraph(root_id="website_root", level=1, graph_name="Website Evidence Graph")
    g.add_node(EvidenceNode("website_root", "modality_root", "Website", modality="website"))

    # URL model's raw features -> sub-evidence nodes. NOTE: features sit
    # under evidence["features"] (a nested dict), NOT flat in evidence
    # directly — confirmed by reading website/inference/url_mlp_inference.py's
    # actual evidence structure: {"hostname": str, "features": {...}, "phishing_probability": float}.
    # An earlier version of this builder assumed a flat structure and
    # would have silently mis-extracted "hostname" and the whole nested
    # "features" dict as if they were individual scalar features —
    # caught by testing against a REAL model prediction, not assumed.
    url_model_output = evidence.get("url_model_output", {})
    url_evidence = url_model_output.get("evidence", {})
    url_features = url_evidence.get("features", {})
    url_feature_ids = []
    for key, value in url_features.items():
        node_id = f"website_url_feature_{key}"
        g.add_node(EvidenceNode(node_id, "feature", key.replace("_", " ").title(), value=value, modality="website"))
        g.add_edge(EvidenceEdge(node_id, "website_root", "belongs_to"))
        url_feature_ids.append(node_id)

    url_agg_id = "website_url_aggregate"
    url_prob = url_evidence.get("phishing_probability")
    g.add_node(EvidenceNode(url_agg_id, "aggregate", "URL Model Phishing Probability", value=url_prob, modality="website"))
    g.add_edge(EvidenceEdge(url_agg_id, "website_root", "belongs_to"))
    for feat_id in url_feature_ids:
        g.add_edge(EvidenceEdge(url_agg_id, feat_id, "derived_from"))

    # Screenshot model, if present
    screenshot_output = evidence.get("screenshot_model_output")
    if screenshot_output is not None:
        screenshot_prob = screenshot_output.get("evidence", {}).get("phishing_probability")
        screenshot_agg_id = "website_screenshot_aggregate"
        g.add_node(EvidenceNode(
            screenshot_agg_id, "aggregate", "Screenshot Model Phishing Probability",
            value=screenshot_prob, modality="website",
        ))
        g.add_edge(EvidenceEdge(screenshot_agg_id, "website_root", "belongs_to"))

    # Fusion aggregate, prediction, confidence
    fused_agg_id = "website_fused_aggregate"
    g.add_node(EvidenceNode(
        fused_agg_id, "aggregate", "Fused Phishing Probability",
        value=evidence.get("fused_phishing_probability"), modality="website",
    ))
    g.add_edge(EvidenceEdge(fused_agg_id, "website_root", "belongs_to"))
    g.add_edge(EvidenceEdge(fused_agg_id, url_agg_id, "derived_from"))
    if screenshot_output is not None:
        g.add_edge(EvidenceEdge(fused_agg_id, "website_screenshot_aggregate", "derived_from"))

    _add_prediction_and_confidence(g, "website", website_output, derived_from_id=fused_agg_id)

    g.validate()
    return g


def _build_chunked_evidence_graph(
    modality: str,
    output: Dict[str, Any],
    chunk_list_key: str,
    chunk_value_key: str,
    mean_key: str,
    max_key: str,
    chunk_label: str,
    sub_feature_key: Optional[str] = None,
) -> EvidenceGraph:
    """
    Shared construction pattern for Email/Document (chunk-based) and
    Voice (window-based) — all three follow the identical shape (a list
    of sub-evidence items, each with a probability, aggregated via
    mean/max), just with different key names per modality's actual
    evidence schema. Not exposed directly — each modality gets its own
    thin, explicitly-named wrapper below so the public API stays
    self-documenting about which modality it's for.

    Args:
        sub_feature_key: optional key, present within EACH item of
            evidence[chunk_list_key], holding a list of named,
            interpretable sub-features for that specific chunk/window
            — e.g. Email/Document's word/segment-occlusion importance,
            Voice's per-window acoustic feature stats. Each entry is
            expected as {"label": str, "value": float}. When present,
            these become "feature" nodes one level below their
            chunk/window — the same role Website's named URL features
            play, just scoped per-chunk instead of per-modality, since
            unlike Website's URL model these three modalities don't
            have a single feature vector for the whole input; their
            interpretable evidence is inherently local to a chunk or
            window. When absent (or a chunk contributes none), that
            chunk/window still gets its sub_evidence node as before —
            this is purely additive, no existing behavior changes.
    """
    evidence = output["evidence"]
    root_id = f"{modality}_root"
    g = EvidenceGraph(root_id=root_id, level=1, graph_name=f"{modality.title()} Evidence Graph")
    g.add_node(EvidenceNode(root_id, "modality_root", modality.title(), modality=modality))

    sub_ids = []
    for item in evidence.get(chunk_list_key, []):
        idx = item.get(f"{chunk_label.lower()}_index", len(sub_ids))
        node_id = f"{modality}_{chunk_label.lower()}_{idx}"
        g.add_node(EvidenceNode(
            node_id, "sub_evidence", f"{chunk_label} {idx}",
            value=item.get(chunk_value_key), modality=modality,
        ))
        g.add_edge(EvidenceEdge(node_id, root_id, "belongs_to"))
        sub_ids.append(node_id)

        if sub_feature_key:
            for feat_i, feat in enumerate(item.get(sub_feature_key) or []):
                feat_id = f"{node_id}_feature_{feat_i}"
                g.add_node(EvidenceNode(
                    feat_id, "feature", str(feat.get("label", f"Feature {feat_i}")),
                    value=feat.get("value"), modality=modality,
                ))
                g.add_edge(EvidenceEdge(feat_id, root_id, "belongs_to"))
                g.add_edge(EvidenceEdge(node_id, feat_id, "derived_from"))

    mean_id = f"{modality}_mean_aggregate"
    g.add_node(EvidenceNode(mean_id, "aggregate", f"Mean {chunk_value_key}", value=evidence.get(mean_key), modality=modality))
    g.add_edge(EvidenceEdge(mean_id, root_id, "belongs_to"))
    for sid in sub_ids:
        g.add_edge(EvidenceEdge(mean_id, sid, "derived_from"))

    max_id = f"{modality}_max_aggregate"
    g.add_node(EvidenceNode(max_id, "aggregate", f"Max {chunk_value_key}", value=evidence.get(max_key), modality=modality))
    g.add_edge(EvidenceEdge(max_id, root_id, "belongs_to"))
    for sid in sub_ids:
        g.add_edge(EvidenceEdge(max_id, sid, "derived_from"))

    # Prediction/confidence derive from whichever aggregate this
    # modality's inference actually uses for its final verdict — Email
    # uses max (a security-conservative choice: one bad chunk anywhere
    # flags the whole email — see email_bilstm_inference.py); Document
    # and Voice both use mean (Document per its evidence-based
    # aggregation fix; Voice per voice_conv1d_inference.py's own
    # predict(), which computes predicted_label/confidence from
    # mean_fake_prob, not max — confirmed by reading that file, not
    # assumed from this module's old docstring, which incorrectly
    # claimed Voice used max. That mismatch never surfaced in earlier
    # single-window test runs because mean == max whenever there's only
    # one window.
    final_agg_id = max_id if modality == "email" else mean_id
    _add_prediction_and_confidence(g, modality, output, derived_from_id=final_agg_id)

    g.validate()
    return g


def build_email_evidence_graph(email_output: Dict[str, Any]) -> EvidenceGraph:
    """
    Build the Email Level 1 graph. Evidence schema (confirmed from
    email/inference/email_bilstm_inference.py):
        evidence = {
            "chunk_predictions": [{chunk_index, phishing_probability,
                "top_words": [{"label": str, "value": float}, ...] or absent,
                ...}, ...],
            "mean_phishing_probability": float, "max_phishing_probability": float, ...
        }
    Final verdict uses MAX across chunks (unlike Document/Voice, which
    use mean) — see that module's own design rationale.

    "top_words" (when present) is real, model-grounded evidence, not an
    invented keyword list: email_bilstm_inference.py computes it by
    masking one word at a time and measuring how much THIS trained
    model's own phishing probability actually moved — the same
    occlusion principle already used to diagnose the Website Module's
    false positives (see [[emdts]] memory), applied to text.
    """
    return _build_chunked_evidence_graph(
        "email", email_output,
        chunk_list_key="chunk_predictions", chunk_value_key="phishing_probability",
        mean_key="mean_phishing_probability", max_key="max_phishing_probability",
        chunk_label="Chunk", sub_feature_key="top_words",
    )


def build_document_evidence_graph(document_output: Dict[str, Any]) -> EvidenceGraph:
    """
    Build the Document Level 1 graph. Evidence schema (confirmed from
    document/inference/document_bilstm_inference.py):
        evidence = {
            "chunk_predictions": [{chunk_index, malicious_probability,
                "top_segments": [{"label": str, "value": float}, ...] or absent,
                ...}, ...],
            "mean_malicious_probability": float, "max_malicious_probability": float, ...
        }
    Final verdict uses MEAN across chunks — a deliberate, evidence-based
    fix (see that module's inference docstring for the full rationale:
    max-aggregation was found to cause severe false positives).

    "top_segments" (when present) is the character-level equivalent of
    Email's "top_words": document_bilstm_inference.py masks sliding
    character windows (not whitespace-delimited words — deliberately,
    since this module's whole reason for being character-level in the
    first place is that obfuscated macro/script content doesn't
    tokenize meaningfully into words; see
    document/preprocessing/tokenizer_utils.py's own docstring) and
    reports which substrings moved the malicious probability most.
    """
    return _build_chunked_evidence_graph(
        "document", document_output,
        chunk_list_key="chunk_predictions", chunk_value_key="malicious_probability",
        mean_key="mean_malicious_probability", max_key="max_malicious_probability",
        chunk_label="Chunk", sub_feature_key="top_segments",
    )


def build_voice_evidence_graph(voice_output: Dict[str, Any]) -> EvidenceGraph:
    """
    Build the Voice Level 1 graph. Evidence schema (confirmed from
    voice/inference/voice_conv1d_inference.py):
        evidence = {
            "window_predictions": [{window_index, fake_probability,
                "acoustic_features": [{"label": str, "value": float}, ...] or absent,
                ...}, ...],
            "mean_fake_probability": float, "max_fake_probability": float,
            "num_windows": int,
        }
    Final verdict uses MEAN across windows (matches predict()'s actual
    logic — see the "final_agg_id" note above).

    "acoustic_features" (when present) isn't a new computation — it's
    the same named MFCC/Chroma/Zero-Crossing-Rate matrix
    audio_feature_extractor.py already builds for the model's own
    input, just also reported as per-window summary stats (mean over
    the window's time frames) instead of being discarded after
    inference. This mirrors Website's URL features: both surface the
    model's own real input, not a separately invented explanation.
    """
    return _build_chunked_evidence_graph(
        "voice", voice_output,
        chunk_list_key="window_predictions", chunk_value_key="fake_probability",
        mean_key="mean_fake_probability", max_key="max_fake_probability",
        chunk_label="Window", sub_feature_key="acoustic_features",
    )


def _add_prediction_and_confidence(
    g: EvidenceGraph, modality: str, output: Dict[str, Any], derived_from_id: str
) -> None:
    """Shared final step for every Level 1 graph: attach Prediction and
    Confidence nodes, linked back to whichever aggregate node actually
    drove the final verdict, and tagged with which model generated them."""
    root_id = g.root_id
    pred_id = f"{modality}_prediction"
    conf_id = f"{modality}_confidence"

    g.add_node(EvidenceNode(pred_id, "prediction", f"Prediction: {output['prediction']}", value=output["prediction"], modality=modality))
    g.add_edge(EvidenceEdge(pred_id, derived_from_id, "derived_from"))
    g.add_edge(EvidenceEdge(pred_id, root_id, "generated_by"))

    # Label deliberately does NOT bake in the confidence value (unlike
    # Prediction's label above, which legitimately shows its value
    # since that value IS a string, displayed nowhere else). draw_graph
    # already appends every confidence/aggregate/feature node's value
    # as a second line automatically — baking the number into the label
    # TOO produced the same value shown twice, at two different
    # roundings ("Confidence: 0.990103" label + "0.990" appended line).
    # Every other node type in this file (aggregates, features,
    # sub_evidence) already follows the single-source pattern this now
    # matches.
    g.add_node(EvidenceNode(conf_id, "confidence", "Confidence", value=output["confidence"], modality=modality))
    g.add_edge(EvidenceEdge(conf_id, derived_from_id, "derived_from"))
    g.add_edge(EvidenceEdge(conf_id, root_id, "generated_by"))
