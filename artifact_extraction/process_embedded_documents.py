"""
artifact_extraction/process_embedded_documents.py

Runs anything found embedded inside a primary input — an extra
document, an extra website URL, extra audio (see extract_artifacts.py's
"embedded_documents"/"embedded_urls"/"embedded_voice" keys) — through
the FULL existing pipeline for that modality — predict -> HAEG -> Trust
Score -> LLM Explanation Engine -> Feedback Repository — as its OWN
independent case, linked back to the case it was found inside via
feedback.repository.record_case()'s extracted_from_case_id.

Each extra item is analyzed ALONGSIDE the artifact it was actually
found inside, not in isolation, whenever that's structurally possible
— extract_artifacts() tags each one with its real discovery context
("email" or "document"), and that context is used here to build a
genuine two-modality HAEG graph (document+website, email+website,
email+document, document+voice, etc.), exactly the shape the primary
artifact already gets. A second link found in a document's text is
just as much "part of that document" as the first one that happened
to become primary — there's no principled reason only the first one
gets checked for contradictions against the document's own content
while the rest are evaluated with no context at all. The one
structural exception is a document nested inside another document:
its context is always None, since HAEG has exactly one document slot,
not two, so there's genuinely nothing to pair it with.

This deliberately does NOT expand HAEG, Trust Score, or the Feedback
Repository to hold two items of the SAME modality in one case (e.g.
two websites together) — that's a different, much riskier change
(ambiguous aggregation, breaks the one-label-per-modality-per-case
assumption the reviewer UI and Kaggle retraining export both depend
on). Pairing an extra item with its single parent artifact is exactly
build_haeg()'s existing two-argument shape; every module this calls
still runs completely unchanged.

Call this BEFORE artifact_extraction.extract_artifacts.
cleanup_temp_artifacts() — an embedded file's temp copy still needs to
exist for predict() to read it here. record_case() makes its own
persistent copy (same as any other document_path/audio_path), so it's
safe to delete the temp original once both this call and cleanup_temp_
artifacts() have run, in that order.
"""

import os
from typing import Any, Dict, List, Optional


def _process_embedded_items(
    items: List[Dict[str, Optional[str]]],
    parent_case_id: int,
    generate_explanation: bool,
    save_haeg_artifacts: bool,
    predictor_factory,
    predict_method: str,
    predict_kwarg: str,
    haeg_kwarg: str,
    record_case_kwarg: str,
    item_label: str,
    document_output: Optional[Dict[str, Any]] = None,
    document_path: Optional[str] = None,
    email_output: Optional[Dict[str, Any]] = None,
    email_subject: Optional[str] = None,
    email_body: Optional[str] = None,
    extra_predict_kwargs: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Shared machinery behind process_embedded_documents/_websites/
    _voice below — they differ in which predictor class, which METHOD
    does the prediction (WebsiteModulePipeline uses analyze(), not
    predict() like the other two — confirmed directly, not assumed,
    since assuming this would have been a real bug), keyword argument
    names, and label, all confirmed from each predictor's own real
    signature the same way every other part of this pipeline was built.

    document_output/email_output are the PRIMARY case's own,
    already-computed predictions for those modalities — reused rather
    than re-run, since re-predicting the same document or email again
    for every extra item would be pure waste (predict() is
    deterministic; the input hasn't changed). document_path/
    email_subject/email_body are the matching raw input, needed only
    so record_case() can store the pairing, the same way it already
    stores document_path alongside website_url for the primary case.
    """
    from EMDTS.haeg.haeg_pipeline import build_haeg
    from EMDTS.trust_score.trust_score_generator import generate_trust_score
    from EMDTS.feedback import repository as fb

    predictor = predictor_factory()
    predict_fn = getattr(predictor, predict_method)
    results = []

    for item in items:
        value = item["value"]
        context = item.get("context")

        prediction_output = predict_fn(**{predict_kwarg: value}, **(extra_predict_kwargs or {}))

        haeg_kwargs = {haeg_kwarg: prediction_output}
        record_kwargs = {record_case_kwarg: value}
        paired_with = None
        if context == "document" and document_output is not None:
            haeg_kwargs["document_output"] = document_output
            record_kwargs["document_path"] = document_path
            paired_with = "document"
        elif context == "email" and email_output is not None:
            haeg_kwargs["email_output"] = email_output
            record_kwargs["email_subject"] = email_subject
            record_kwargs["email_body"] = email_body
            paired_with = "email"

        # Only ever present for website items, and only when the
        # caller asked to keep it (extra_predict_kwargs carries
        # keep_screenshot=True) — mirrors main.py's own primary-case
        # handling: record_case() makes its own permanent copy, then
        # this temp original is deleted once that copy exists.
        screenshot_temp_path = prediction_output.get("screenshot_path")
        if screenshot_temp_path:
            record_kwargs["website_screenshot_path"] = screenshot_temp_path

        haeg_result = build_haeg(**haeg_kwargs)
        # Recorded on the graph itself (not a schema change — haeg_json
        # is stored as-is, so this rides along in the same blob) so a
        # later reader (e.g. the results page) can reliably tell which
        # of this case's modalities is the SAME document/email as the
        # primary case's own (redundant to show again) versus which is
        # the genuinely new item this case is actually about. Prefixed
        # with an underscore since it's this module's own bookkeeping,
        # not one of HAEG's own real fields.
        haeg_result["_paired_with"] = paired_with
        trust_score_result = generate_trust_score(haeg_result)

        explanation_result = None
        if generate_explanation:
            if os.environ.get("GEMINI_API_KEY"):
                from EMDTS.llm.explanation_engine import ExplanationEngine
                explanation_result = ExplanationEngine().explain(haeg_result, trust_score_result)
            else:
                print(f"  NOTE: GEMINI_API_KEY not set — skipping explanation for embedded {item_label} {value}")

        try:
            case_id = fb.record_case(
                haeg_result,
                trust_score_result=trust_score_result,
                explanation_result=explanation_result,
                extracted_from_case_id=parent_case_id,
                **record_kwargs,
            )
        finally:
            if screenshot_temp_path and os.path.exists(screenshot_temp_path):
                from EMDTS.website.preprocessing.screenshot_capture import delete_screenshot
                delete_screenshot(screenshot_temp_path)

        haeg_artifacts = None
        if save_haeg_artifacts:
            from EMDTS.haeg.persist_artifacts import save_haeg_artifacts as _save_haeg_artifacts

            # Same treatment as main.py's own primary-case call: every
            # linked case gets the same JSON/visualization/CSV-row
            # audit trail, not just the primary one — never raises,
            # see that function's own docstring.
            haeg_artifacts = _save_haeg_artifacts(
                case_id, haeg_result, trust_score_result=trust_score_result, explanation_result=explanation_result,
            )

        results.append({
            "case_id": case_id,
            "source": value,
            "paired_with": paired_with,
            "prediction": prediction_output["prediction"],
            "confidence": prediction_output["confidence"],
            "haeg_result": haeg_result,
            "trust_score_result": trust_score_result,
            "explanation_result": explanation_result,
            "haeg_artifacts": haeg_artifacts,
        })

    return results


def process_embedded_documents(
    embedded_documents: List[Dict[str, Optional[str]]],
    parent_case_id: int,
    generate_explanation: bool = True,
    save_haeg_artifacts: bool = True,
    email_output: Optional[Dict[str, Any]] = None,
    email_subject: Optional[str] = None,
    email_body: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Args:
        embedded_documents: entries from extract_artifacts()'s
            "embedded_documents" key — {"value": file_path, "context": ...}.
            context is "email" for an email attachment beyond the
            first (paired with that same email below), or None for a
            document nested inside another document — that one can
            never be paired with anything, since HAEG has exactly one
            document slot, not two, so document+document isn't a valid
            graph the way document+email or document+website is.
        parent_case_id: the case_id these were found inside — recorded
            on each sub-case as extracted_from_case_id.
        generate_explanation: whether to also call the LLM Explanation
            Engine for each sub-case. Needs GEMINI_API_KEY; skipped
            gracefully (with a printed note) if it isn't set, rather
            than failing the whole thing over an optional step.
        save_haeg_artifacts: same meaning as main.analyze()'s own
            parameter of the same name — when True (the default),
            each linked case's HAEG JSON, graph visualizations, and
            explanation-log row are written under outputs/ too, same
            as the primary case's — see haeg/persist_artifacts.py.
        email_output/email_subject/email_body: the primary case's own,
            already-computed email prediction and raw input — passed
            through only for entries whose context is "email".

    Returns:
        One result dict per document processed, in the same order as
        embedded_documents:
        {
            "case_id": int,      # the new, linked case's own ID
            "source": str,       # the file path analyzed
            "paired_with": "email" or None,
            "prediction": str,
            "confidence": float,
            "haeg_result": {...},
            "trust_score_result": {...},
            "explanation_result": {...} or None,
            "haeg_artifacts": {...} or None,  # from
                # haeg.persist_artifacts.save_haeg_artifacts();
                # None when save_haeg_artifacts=False
        }
    """
    from EMDTS.document.inference.document_bilstm_inference import DocumentBiLSTMPredictor

    return _process_embedded_items(
        embedded_documents, parent_case_id, generate_explanation, save_haeg_artifacts,
        predictor_factory=DocumentBiLSTMPredictor, predict_method="predict",
        predict_kwarg="file_path", haeg_kwarg="document_output", record_case_kwarg="document_path",
        item_label="document",
        email_output=email_output, email_subject=email_subject, email_body=email_body,
    )


def process_embedded_websites(
    embedded_urls: List[Dict[str, Optional[str]]],
    parent_case_id: int,
    generate_explanation: bool = True,
    save_haeg_artifacts: bool = True,
    document_output: Optional[Dict[str, Any]] = None,
    document_path: Optional[str] = None,
    email_output: Optional[Dict[str, Any]] = None,
    email_subject: Optional[str] = None,
    email_body: Optional[str] = None,
    keep_screenshot: bool = False,
) -> List[Dict[str, Any]]:
    """
    Same as process_embedded_documents(), for URLs from
    extract_artifacts()'s "embedded_urls" key — every additional link
    found beyond the one that became the primary "website" artifact.

    Each entry's "context" ("email" or "document") says which artifact
    this URL was actually found inside — passed through to build a
    genuine two-modality HAEG graph pairing the URL with that same
    email or document (reusing its already-computed prediction, not
    re-running it), exactly like the primary website artifact already
    gets paired with whatever else was in its case. Pass the primary
    case's own document_output/email_output (and matching raw
    document_path or email_subject/email_body) so there's something to
    pair with; a context this case has no matching output for falls
    back to a website-only graph.

    keep_screenshot: same meaning as WebsiteModulePipeline.analyze()'s
        own parameter — was False for every one of these by omission
        until now (a real, confirmed bug: only the primary case's
        website analysis was ever asked to keep its screenshot, so
        every linked one silently fell back to the pipeline's own
        default and had its screenshot deleted regardless of what the
        caller wanted). Callers that want screenshots kept for the
        primary artifact should pass the same value here too, or a
        case's own extra links will have no screenshot to review or
        retrain from even though the primary one does.

    Result dicts add "paired_with" (the modality it was actually fused
    with in its HAEG graph — "document", "email", or None), on top of
    process_embedded_documents()'s usual shape.
    """
    from EMDTS.website.inference.website_fusion import WebsiteModulePipeline

    return _process_embedded_items(
        embedded_urls, parent_case_id, generate_explanation, save_haeg_artifacts,
        predictor_factory=WebsiteModulePipeline, predict_method="analyze",
        predict_kwarg="url", haeg_kwarg="website_output", record_case_kwarg="website_url",
        item_label="URL",
        document_output=document_output, document_path=document_path,
        email_output=email_output, email_subject=email_subject, email_body=email_body,
        extra_predict_kwargs={"keep_screenshot": keep_screenshot},
    )


def process_embedded_voice(
    embedded_audio: List[Dict[str, Optional[str]]],
    parent_case_id: int,
    generate_explanation: bool = True,
    save_haeg_artifacts: bool = True,
    document_output: Optional[Dict[str, Any]] = None,
    document_path: Optional[str] = None,
    email_output: Optional[Dict[str, Any]] = None,
    email_subject: Optional[str] = None,
    email_body: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Same as process_embedded_websites(), for audio files from
    extract_artifacts()'s "embedded_voice" key — every additional
    audio file found beyond the one that became the primary "voice"
    artifact (e.g. a second voice-message attachment on an email, or a
    second audio file embedded in a .docx), paired with the email or
    document it was actually found inside the same way.
    """
    from EMDTS.voice.inference.voice_conv1d_inference import VoiceConv1DPredictor

    return _process_embedded_items(
        embedded_audio, parent_case_id, generate_explanation, save_haeg_artifacts,
        predictor_factory=VoiceConv1DPredictor, predict_method="predict",
        predict_kwarg="audio_path", haeg_kwarg="voice_output", record_case_kwarg="audio_path",
        item_label="audio file",
        document_output=document_output, document_path=document_path,
        email_output=email_output, email_subject=email_subject, email_body=email_body,
    )
