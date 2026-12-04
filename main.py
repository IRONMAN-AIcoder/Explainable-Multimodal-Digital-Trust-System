"""
main.py

The single, real entry point for Phase 8 — Complete System Integration.
Wires together every component built across Phases 1-7 into one actual
pipeline, replacing the pattern every test script in this project has
used until now (a person manually filling in which modality's input
goes where, then manually calling each stage in sequence). This is the
first place any of these pieces have been called together as a genuine
end-to-end system rather than separately-tested pieces:

    raw input
      -> Adaptive Input Manager (validates what was given)
      -> Artifact Extraction Module (prepares it; discovers anything
         embedded inside it — a URL in an email or document, an
         attachment, audio embedded in an office file)
      -> the right prediction module(s) for whatever's actually present
      -> HAEG (build_haeg)
      -> Trust Score Generator (generate_trust_score)
      -> LLM Explanation Engine (ExplanationEngine.explain) — optional,
         skipped gracefully (not an error) if GEMINI_API_KEY isn't set
      -> Feedback Repository (record_case)
      -> if the input contained a document embedded inside another
         document, that gets analyzed too, as its own independent,
         linked case (process_embedded_documents)

Every module this calls runs completely unchanged — confirmed by using
each one's real, exact signature rather than assumed ones. This only
orchestrates them; it doesn't reimplement anything any of them already do.
"""

import os
import sys
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)


def analyze(
    url: Optional[str] = None,
    email_subject: Optional[str] = None,
    email_body: Optional[str] = None,
    email_eml_path: Optional[str] = None,
    document_path: Optional[str] = None,
    document_html_content: Optional[str] = None,
    audio_path: Optional[str] = None,
    generate_explanation: bool = True,
    keep_website_screenshot: bool = False,
    save_haeg_artifacts: bool = True,
) -> Dict[str, Any]:
    """
    Runs one full analysis, start to finish, from raw input to a
    recorded, explained case in the Feedback Repository.

    Args:
        url, email_subject, email_body, email_eml_path, document_path,
            document_html_content, audio_path: same meaning as
            adaptive_input_manager.input_manager.process_input() —
            give whatever you actually have; at least one is
            required. document_html_content accepts pasted HTML
            markup directly (no file needed) — HTML specifically,
            since a .html file's content IS its own plain-text
            representation; PDF/Word/Excel can't be pasted the same
            way without losing the structure the trained model
            actually relies on, so give those as real files via
            document_path instead. Anything embedded inside what you
            give (a URL in an email/document's text, an attachment,
            audio inside a .docx/.xlsx) is discovered automatically —
            you don't need to already know it's there.
        generate_explanation: whether to call the LLM Explanation
            Engine, for both this case and any embedded-document
            sub-case. Needs GEMINI_API_KEY; skipped gracefully (with a
            printed note, not an error) if it isn't set — same pattern
            used throughout this project's own test scripts.
        keep_website_screenshot: passed through to the Website
            Module's own analyze() — when True, the captured
            screenshot is kept and recorded in the Feedback
            Repository (and then deleted once recorded) rather than
            being deleted immediately after inference with nothing
            kept.
        save_haeg_artifacts: whether to write this case's (and every
            linked case's) full HAEG result, per-modality/Level-3
            graph visualizations, and explanation-log row to disk
            under outputs/ — see haeg/persist_artifacts.py. On by
            default so every real case builds up the same browsable
            audit trail the project's own test scripts have always
            produced for one-off manual runs; set False to skip it
            (e.g. for a load test, or an environment without
            matplotlib). Never raises even if a write fails — see
            that module's own docstring — so this is safe to leave on
            unconditionally.

    Returns:
        {
            "case_id": int,
            "available_modalities": [...],       # what was actually analyzed,
                                                   # including anything
                                                   # discovered embedded
                                                   # inside the input — not
                                                   # just what was explicitly
                                                   # given
            "predictions": {modality: {...}},     # each modality's own raw
                                                   # prediction output
            "haeg_result": {...},
            "trust_score_result": {...},
            "explanation_result": {...} or None,  # None if generate_explanation
                                                   # was False, or the API call
                                                   # was skipped/unavailable
            "combined_explanation": str or None,  # one narrative synthesizing
                                                   # the primary case with
                                                   # every linked case, once
                                                   # they all exist -- None
                                                   # when there were no linked
                                                   # cases to combine, or the
                                                   # same skip/failure reasons
                                                   # as explanation_result
            "embedded_document_results": [...],   # from process_embedded_documents()
            "embedded_website_results": [...],    # from process_embedded_websites()
            "embedded_voice_results": [...],      # from process_embedded_voice()
                                                   # (all three: empty list when
                                                   # nothing extra of that kind
                                                   # was found, never absent)
            "haeg_artifacts": {...} or None,      # from
                                                   # haeg.persist_artifacts.save_haeg_artifacts()
                                                   # for THIS (primary) case only —
                                                   # linked cases get their own,
                                                   # written inside
                                                   # process_embedded_*() and not
                                                   # returned here. None when
                                                   # save_haeg_artifacts=False.
        }

    Raises:
        adaptive_input_manager.input_manager.InputValidationError: if
            nothing was given, or anything given is malformed. Carries
            every problem found, not just the first.
    """
    from EMDTS.adaptive_input_manager.input_manager import process_input
    from EMDTS.artifact_extraction.extract_artifacts import cleanup_temp_artifacts, extract_artifacts
    from EMDTS.artifact_extraction.process_embedded_documents import (
        process_embedded_documents,
        process_embedded_voice,
        process_embedded_websites,
    )
    from EMDTS.feedback import repository as fb
    from EMDTS.haeg.haeg_pipeline import build_haeg
    from EMDTS.trust_score.trust_score_generator import generate_trust_score

    validated_input = process_input(
        url=url,
        email_subject=email_subject,
        email_body=email_body,
        email_eml_path=email_eml_path,
        document_path=document_path,
        document_html_content=document_html_content,
        audio_path=audio_path,
    )
    artifacts = extract_artifacts(validated_input)
    screenshot_temp_path: Optional[str] = None

    try:
        predictions: Dict[str, Any] = {}

        if "website" in artifacts:
            from EMDTS.website.inference.website_fusion import WebsiteModulePipeline

            website_result = WebsiteModulePipeline().analyze(
                artifacts["website"]["url"], keep_screenshot=keep_website_screenshot,
            )
            predictions["website"] = website_result
            screenshot_temp_path = website_result.get("screenshot_path")

        if "email" in artifacts:
            from EMDTS.email.inference.email_bilstm_inference import EmailBiLSTMPredictor

            predictions["email"] = EmailBiLSTMPredictor().predict(**artifacts["email"])

        if "document" in artifacts:
            from EMDTS.document.inference.document_bilstm_inference import DocumentBiLSTMPredictor

            predictions["document"] = DocumentBiLSTMPredictor().predict(**artifacts["document"])

        if "voice" in artifacts:
            from EMDTS.voice.inference.voice_conv1d_inference import VoiceConv1DPredictor

            predictions["voice"] = VoiceConv1DPredictor().predict(**artifacts["voice"])

        haeg_result = build_haeg(
            website_output=predictions.get("website"),
            email_output=predictions.get("email"),
            document_output=predictions.get("document"),
            voice_output=predictions.get("voice"),
        )

        trust_score_result = generate_trust_score(haeg_result)

        explanation_result = None
        if generate_explanation:
            if os.environ.get("GEMINI_API_KEY"):
                from EMDTS.llm.explanation_engine import ExplanationEngine

                explanation_result = ExplanationEngine().explain(haeg_result, trust_score_result)
            else:
                print("NOTE: GEMINI_API_KEY not set — skipping explanation.")

        case_id = fb.record_case(
            haeg_result,
            trust_score_result=trust_score_result,
            explanation_result=explanation_result,
            website_url=artifacts.get("website", {}).get("url"),
            email_subject=artifacts.get("email", {}).get("subject"),
            email_body=artifacts.get("email", {}).get("body"),
            document_path=artifacts.get("document", {}).get("file_path"),
            audio_path=artifacts.get("voice", {}).get("audio_path"),
            website_screenshot_path=screenshot_temp_path,
        )

        haeg_artifacts = None
        if save_haeg_artifacts:
            from EMDTS.haeg.persist_artifacts import save_haeg_artifacts as _save_haeg_artifacts

            # explanation_result is passed as gathered above — may be
            # None (generate_explanation=False, or the API call was
            # skipped/failed), in which case the CSV row is simply
            # not written for this case; the JSON/visualizations are
            # unaffected either way. Never raises — see that
            # function's own docstring.
            haeg_artifacts = _save_haeg_artifacts(
                case_id, haeg_result, trust_score_result=trust_score_result, explanation_result=explanation_result,
            )

        embedded_document_results: List[Dict[str, Any]] = []
        if artifacts.get("embedded_documents"):
            embedded_document_results = process_embedded_documents(
                artifacts["embedded_documents"],
                parent_case_id=case_id,
                generate_explanation=generate_explanation,
                save_haeg_artifacts=save_haeg_artifacts,
                email_output=predictions.get("email"),
                email_subject=artifacts.get("email", {}).get("subject"),
                email_body=artifacts.get("email", {}).get("body"),
            )

        # Extra URLs/audio get paired with the actual email or document
        # they were found inside — the primary case's own, already-
        # computed predictions and raw input are passed through so
        # each one gets a genuine two-modality HAEG graph, the same
        # shape the primary artifact already has, rather than being
        # evaluated as an isolated, context-free website/voice graph.
        embedded_website_results: List[Dict[str, Any]] = []
        if artifacts.get("embedded_urls"):
            embedded_website_results = process_embedded_websites(
                artifacts["embedded_urls"],
                parent_case_id=case_id,
                generate_explanation=generate_explanation,
                save_haeg_artifacts=save_haeg_artifacts,
                document_output=predictions.get("document"),
                document_path=artifacts.get("document", {}).get("file_path"),
                email_output=predictions.get("email"),
                email_subject=artifacts.get("email", {}).get("subject"),
                email_body=artifacts.get("email", {}).get("body"),
                keep_screenshot=keep_website_screenshot,
            )

        embedded_voice_results: List[Dict[str, Any]] = []
        if artifacts.get("embedded_voice"):
            embedded_voice_results = process_embedded_voice(
                artifacts["embedded_voice"],
                parent_case_id=case_id,
                generate_explanation=generate_explanation,
                save_haeg_artifacts=save_haeg_artifacts,
                document_output=predictions.get("document"),
                document_path=artifacts.get("document", {}).get("file_path"),
                email_output=predictions.get("email"),
                email_subject=artifacts.get("email", {}).get("subject"),
                email_body=artifacts.get("email", {}).get("body"),
            )

        # Once every linked case (if any) has been created, they can
        # be combined into one cohesive narrative — this has to happen
        # last, after the loop above, since a combined explanation
        # can't be written before the things it's combining exist.
        # Only attempted when there actually IS something to combine
        # (a case with no extras has nothing for this to add over its
        # own existing overall_explanation) and generate_explanation
        # wasn't turned off. Reuses the same graceful-degradation
        # pattern as every other LLM call in this pipeline: skipped
        # quietly without GEMINI_API_KEY, and a failed/timed-out call
        # just leaves the primary case's own overall_explanation as
        # the fallback rather than the whole analysis failing over an
        # optional step.
        combined_explanation = None
        all_linked_case_ids = (
            [r["case_id"] for r in embedded_document_results]
            + [r["case_id"] for r in embedded_website_results]
            + [r["case_id"] for r in embedded_voice_results]
        )
        if generate_explanation and all_linked_case_ids:
            if os.environ.get("GEMINI_API_KEY"):
                from EMDTS.llm.explanation_engine import ExplanationEngine

                primary_case = fb.get_case(case_id)
                linked_case_dicts = [fb.get_case(cid) for cid in all_linked_case_ids]
                combined_explanation = ExplanationEngine().combine_family(primary_case, linked_case_dicts)
                if combined_explanation:
                    fb.update_case_combined_explanation(case_id, combined_explanation)
            else:
                print("NOTE: GEMINI_API_KEY not set — skipping combined explanation.")

        return {
            "case_id": case_id,
            "available_modalities": artifacts["available_modalities"],
            "predictions": predictions,
            "haeg_result": haeg_result,
            "trust_score_result": trust_score_result,
            "explanation_result": explanation_result,
            "combined_explanation": combined_explanation,
            "embedded_document_results": embedded_document_results,
            "embedded_website_results": embedded_website_results,
            "embedded_voice_results": embedded_voice_results,
            "haeg_artifacts": haeg_artifacts,
        }
    finally:
        # record_case() already made its own permanent copy of the
        # screenshot (same as document_path/audio_path) — this original
        # is the caller's responsibility to delete per website_fusion.py's
        # own analyze() docstring, done here rather than left to whoever
        # calls analyze() to remember.
        if screenshot_temp_path and os.path.exists(screenshot_temp_path):
            from EMDTS.website.preprocessing.screenshot_capture import delete_screenshot

            delete_screenshot(screenshot_temp_path)
        cleanup_temp_artifacts(artifacts)
