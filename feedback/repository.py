"""
feedback/repository.py

Phase 7 — Feedback Repository. Per spec: persistent storage for user
feedback, expert validation, predictions, confidence scores, HAEG
graphs, trust scores, explanations, and verified labels; historical
case retrieval; and a continual-learning trigger that fires once a
modality accumulates enough VERIFIED feedback — not on every raw
submission.

Reads HAEG's node/edge JSON generically via node_type/modality/
relationship (the same approach llm/prompt_builder.py and
trust_score/trust_score_generator.py use) rather than hardcoding
per-modality node_id strings, except in the three documented
weak-spot detectors below, which are deliberately modality-specific
because they each cite a SPECIFIC real finding from earlier phases —
generic code can't express "this matches a pattern we found by
testing", only these targeted checks can.
"""

import csv
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from EMDTS.common.filename_utils import fit_filename
from EMDTS.configs import feedback_config
from EMDTS.feedback.schema import get_connection

VALID_MODALITIES = frozenset({"website", "email", "document", "voice"})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_valid_modality(modality: str) -> None:
    if modality not in VALID_MODALITIES:
        raise ValueError(f"Unknown modality {modality!r}, expected one of {sorted(VALID_MODALITIES)}")


# --------------------------------------------------------------------------
# Recording a case
# --------------------------------------------------------------------------

def record_case(
    haeg_result: Dict[str, Any],
    trust_score_result: Optional[Dict[str, Any]] = None,
    explanation_result: Optional[Dict[str, Any]] = None,
    website_url: Optional[str] = None,
    email_subject: Optional[str] = None,
    email_body: Optional[str] = None,
    document_path: Optional[str] = None,
    audio_path: Optional[str] = None,
    website_screenshot_path: Optional[str] = None,
    extracted_from_case_id: Optional[int] = None,
) -> int:
    """
    Stores one full analysis run. This is the repository's entry point
    — call it once per HAEG analysis, right after build_haeg() (and,
    when available, generate_trust_score()/ExplanationEngine.explain()),
    to build up the case history feedback and similarity retrieval both
    depend on.

    Args:
        haeg_result: the dict returned by haeg.haeg_pipeline.build_haeg().
        trust_score_result: the dict returned by
            trust_score.trust_score_generator.generate_trust_score(),
            if it was run for this analysis. When omitted,
            overall_trust_score is stored as NULL rather than falling
            back to HAEG's own provisional placeholder — mixing a real
            0-100 trust score with a 0-1 provisional risk reading in
            the same column would make later similarity queries
            compare two different scales without knowing it.
        explanation_result: the dict returned by
            llm.explanation_engine.ExplanationEngine.explain(), if it
            was run for this analysis.
        website_url, email_subject, email_body, document_path,
            audio_path: the ACTUAL raw input that was analyzed for
            whichever modalities are present in this case — pass
            whichever apply, same as haeg_pipeline.build_haeg()'s own
            optional-per-modality shape. Without these, the repository
            can tell you a prediction was disputed and later verified,
            but has nothing usable to actually retrain on — HAEG's own
            graph only ever stores DERIVED evidence (features,
            occlusion words, MFCC values), never the original input
            itself (confirmed directly: the full text of a real email
            body does not appear anywhere in its own HAEG graph, only
            a handful of individually-scored words). document_path and
            audio_path are COPIED into
            configs.feedback_config.RAW_INPUTS_DIR at record time, not
            referenced at their original location — a path handed in
            today might be a temp file, or might simply be moved or
            deleted long before this case is ever pulled for
            retraining. See export_verified_feedback_for_retraining().
        website_screenshot_path: same idea, for the Website modality's
            screenshot specifically. Only ever pass this when it was
            captured with keep_screenshot=True — see
            website.inference.screenshot_inference.
            ScreenshotModelPredictor.predict()'s own docstring; by
            default a screenshot is always deleted right after
            inference and there is nothing to pass here. Also COPIED
            into RAW_INPUTS_DIR, same as document_path/audio_path — the
            caller remains responsible for deleting the ORIGINAL
            temp file this points at (via
            website.preprocessing.screenshot_capture.delete_screenshot)
            once record_case() returns, since record_case() only ever
            copies, never takes ownership of deleting a caller's file.
        extracted_from_case_id: set this when THIS case exists because
            a document embedded inside another case's document was
            pulled out and analyzed on its own (see
            artifact_extraction.process_embedded_documents) — links the
            two cases together rather than leaving the connection lost
            entirely once both are just rows in the same table.
            Defaults to None for an ordinary, standalone case.

    Returns:
        The new case's case_id.
    """
    available_modalities = sorted(haeg_result["available_modalities"])
    level1 = haeg_result["level1"]
    level3_nodes = haeg_result["level3"]["nodes"]

    overall_verdict = None
    for node in level3_nodes:
        if node["modality"] is None and node["node_type"] == "prediction":
            overall_verdict = node["value"]
            break

    overall_trust_score = trust_score_result["trust_score"] if trust_score_result else None

    # A real, confirmed inconsistency: HAEG's own Level 3 verdict above is
    # derived from the RAW risk average alone (see level3_builder.py) —
    # it has no knowledge of Trust Score Generator's contradiction
    # penalty, since that penalty is computed later, in a separate step.
    # A case can legitimately have a raw risk average just under 0.5
    # (HAEG says "Trustworthy") while a contradiction penalty still pulls
    # the FINAL trust_score below 50 (which should read as "Risk") —
    # producing exactly the "Trustworthy" verdict next to a sub-50 score
    # a reviewer would rightly flag as inconsistent. Once the real,
    # final trust_score exists, it — and the SAME 50-point threshold
    # this project's own real cases already confirm is the actual
    # cutoff — is the authoritative source for the verdict; HAEG's own
    # Level 3 node is only a fallback for the rare case where trust_score_
    # result itself is unavailable (e.g. Trust Score Generator was never
    # run for this call).
    if trust_score_result is not None:
        overall_verdict = "Risk" if overall_trust_score < 50 else "Trustworthy"

    with get_connection() as conn:
        cursor = conn.execute(
            """INSERT INTO cases
               (created_at, available_modalities, overall_verdict, overall_trust_score,
                haeg_json, trust_score_json, explanation_json,
                website_url, email_subject, email_body, document_path, audio_path,
                website_screenshot_path, extracted_from_case_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                _now(),
                json.dumps(available_modalities),
                overall_verdict,
                overall_trust_score,
                json.dumps(haeg_result),
                json.dumps(trust_score_result) if trust_score_result else None,
                json.dumps(explanation_result) if explanation_result else None,
                website_url, email_subject, email_body,
                None, None, None,  # document_path/audio_path/website_screenshot_path filled in below, after case_id exists
                extracted_from_case_id,
            ),
        )
        case_id = cursor.lastrowid

        # Copy raw files in now that case_id is known (the copy needs
        # somewhere to live named by case, and case_id only exists
        # after the INSERT above), then update those columns.
        stored_document_path = _copy_raw_input(document_path, case_id, "document") if document_path else None
        stored_audio_path = _copy_raw_input(audio_path, case_id, "audio") if audio_path else None
        stored_screenshot_path = (
            _copy_raw_input(website_screenshot_path, case_id, "website_screenshot") if website_screenshot_path else None
        )
        if stored_document_path or stored_audio_path or stored_screenshot_path:
            conn.execute(
                "UPDATE cases SET document_path = ?, audio_path = ?, website_screenshot_path = ? WHERE case_id = ?",
                (stored_document_path, stored_audio_path, stored_screenshot_path, case_id),
            )

        for modality in available_modalities:
            modality_nodes = {n["node_id"]: n for n in level1[modality]["nodes"]}
            pred_node = modality_nodes.get(f"{modality}_prediction")
            conf_node = modality_nodes.get(f"{modality}_confidence")
            if pred_node is None or conf_node is None:
                continue  # shouldn't happen for a valid HAEG result, but never crash recording a case over it
            conn.execute(
                """INSERT INTO modality_predictions (case_id, modality, prediction, confidence)
                   VALUES (?, ?, ?, ?)""",
                (case_id, modality, pred_node["value"], conf_node["value"]),
            )

        return case_id


def _copy_raw_input(source_path: str, case_id: int, kind: str) -> str:
    """Copies a raw input file into this repository's own persistent
    storage (configs.feedback_config.RAW_INPUTS_DIR/case_<id>/), so it
    survives regardless of what happens to the original path later.
    Returns the new, stored path."""
    case_dir = os.path.join(feedback_config.RAW_INPUTS_DIR, f"case_{case_id}")
    os.makedirs(case_dir, exist_ok=True)
    ext = os.path.splitext(source_path)[1]
    generic_name = f"{kind}{ext}"

    # Documents and audio keep their ORIGINAL file name (e.g.
    # "Invoice_March.docx") rather than the generic "document.docx" this
    # used to write — the stored path's basename is what the results page
    # and the combined LLM explanation show for that input, so a generic
    # name made every document read as "document.docx". Nothing else
    # depends on the stored name: retraining export names its own copy
    # case_<id><ext>, and format/label detection only reads the extension.
    # A screenshot's source name is just a capture-time temp name with no
    # meaning to a reader, so it keeps the fixed name.
    if kind in ("document", "audio"):
        dest_name = fit_filename(
            case_dir, os.path.basename(source_path), fallback=generic_name,
            reserve=len(kind) + 1,  # room for the "<kind>_" collision prefix below
        )
        if os.path.exists(os.path.join(case_dir, dest_name)):
            dest_name = f"{kind}_{dest_name}"  # same name already stored for this case — never overwrite it
    else:
        dest_name = generic_name

    dest_path = os.path.join(case_dir, dest_name)
    shutil.copy2(source_path, dest_path)
    return dest_path


# --------------------------------------------------------------------------
# Known weak-spot detectors — each cites the specific real finding it
# checks for; see feedback_config.py's module docstring for why this
# is triage, not verification.
# --------------------------------------------------------------------------

def _looks_like_url(text: str) -> bool:
    text = text.lower().strip()
    return text.startswith("http://") or text.startswith("https://") or text.startswith("www.")


def _website_saturation_pattern(haeg_result: Dict[str, Any], original_prediction: str, submitted_label: str) -> Optional[str]:
    """Website's URL-feature MLP was found, through real testing, to be
    saturated/overconfident — producing high-confidence Phishing calls
    on legitimate URLs that regularization only partially fixed (a
    documented, still-open limitation, not silently assumed solved).
    Matches when a high-confidence Phishing call is specifically being
    disputed toward Legitimate — the exact documented failure direction."""
    if original_prediction != "Phishing" or submitted_label != "Legitimate":
        return None
    website_graph = haeg_result.get("level1", {}).get("website")
    if not website_graph:
        return None
    for node in website_graph["nodes"]:
        if node["node_type"] == "confidence" and node["value"] is not None and node["value"] >= 0.95:
            return "matches the documented Website saturation pattern (high-confidence Phishing disputed toward Legitimate)"
    return None


def _document_single_chunk_pattern(haeg_result: Dict[str, Any]) -> Optional[str]:
    """Short/sparse documents that produce only a single chunk remain an
    open, documented calibration gap for Document — mean/max
    aggregation across chunks can't help when there's only one chunk to
    begin with. Matches whenever this case's document evidence has
    exactly one chunk."""
    document_graph = haeg_result.get("level1", {}).get("document")
    if not document_graph:
        return None
    chunk_count = sum(1 for n in document_graph["nodes"] if n["node_type"] == "sub_evidence")
    if chunk_count == 1:
        return "matches the documented Document single-chunk calibration gap"
    return None


def _email_link_density_pattern(haeg_result: Dict[str, Any]) -> Optional[str]:
    """A real benign multi-link newsletter was found, during live LLM
    Explanation Engine testing, to be flagged Phishing because several
    near-identical URLs in one chunk each carried a large occlusion
    impact — link density standing in for actual content. Matches when
    any chunk's top evidence is dominated (3+) by URL-shaped words."""
    email_graph = haeg_result.get("level1", {}).get("email")
    if not email_graph:
        return None
    nodes_by_id = {n["node_id"]: n for n in email_graph["nodes"]}
    children_of: Dict[str, List[str]] = {}
    for edge in email_graph["edges"]:
        if edge["relationship"] == "derived_from":
            children_of.setdefault(edge["source"], []).append(edge["target"])

    for node in email_graph["nodes"]:
        if node["node_type"] != "sub_evidence":
            continue
        children = [nodes_by_id[c] for c in children_of.get(node["node_id"], []) if c in nodes_by_id]
        url_like_count = sum(1 for c in children if _looks_like_url(c["label"]))
        if url_like_count >= 3:
            return "matches the documented Email link-density false-positive pattern (chunk dominated by similar URLs)"
    return None


def _matches_known_weak_spot(
    modality: str, haeg_result: Dict[str, Any], original_prediction: str, submitted_label: str
) -> Optional[str]:
    """Returns a human-readable reason string if this case matches a
    documented weak spot for the disputed modality, else None. Voice has
    no entry here deliberately — its one major documented gap (the
    voice-conversion training-data coverage gap) was already fixed by
    retraining, not left open, so there's no current pattern to flag."""
    if modality == "website":
        return _website_saturation_pattern(haeg_result, original_prediction, submitted_label)
    if modality == "document":
        return _document_single_chunk_pattern(haeg_result)
    if modality == "email":
        return _email_link_density_pattern(haeg_result)
    return None


# --------------------------------------------------------------------------
# Feedback submission and verification
# --------------------------------------------------------------------------

def submit_feedback(case_id: int, modality: str, submitted_label: str, submitted_by: Optional[str] = None) -> Dict[str, Any]:
    """
    Records one dispute against a specific modality's prediction within
    a case. Computes this feedback's priority score immediately (for
    the human-review queue — see get_pending_feedback()), but does NOT
    verify it: nothing here decides whether the dispute is correct.

    Args:
        case_id: from a prior record_case() call.
        modality: which modality's prediction this disputes.
        submitted_label: what the submitter believes the correct label
            should have been.
        submitted_by: optional identifier for who submitted this.

    Returns:
        {"feedback_id": int, "priority_score": float, "priority_reason": str}

    Raises:
        ValueError: unknown modality, or case_id doesn't exist.
    """
    _require_valid_modality(modality)

    with get_connection() as conn:
        case_row = conn.execute("SELECT haeg_json FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        if case_row is None:
            raise ValueError(f"No case with case_id={case_id}")
        haeg_result = json.loads(case_row["haeg_json"])

        pred_row = conn.execute(
            "SELECT prediction, confidence FROM modality_predictions WHERE case_id = ? AND modality = ?",
            (case_id, modality),
        ).fetchone()
        if pred_row is None:
            raise ValueError(f"Case {case_id} has no {modality!r} prediction to dispute.")
        original_prediction, original_confidence = pred_row["prediction"], pred_row["confidence"]

        weak_spot_reason = _matches_known_weak_spot(modality, haeg_result, original_prediction, submitted_label)
        priority_score = round((1.0 - original_confidence) + (feedback_config.KNOWN_WEAK_SPOT_PRIORITY_BONUS if weak_spot_reason else 0.0), 6)
        priority_reason = f"Original confidence {original_confidence:.3f}" + (f"; {weak_spot_reason}" if weak_spot_reason else "")

        cursor = conn.execute(
            """INSERT INTO feedback
               (case_id, modality, submitted_label, submitted_by, submitted_at, priority_score, priority_reason)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (case_id, modality, submitted_label, submitted_by, _now(), priority_score, priority_reason),
        )
        return {"feedback_id": cursor.lastrowid, "priority_score": priority_score, "priority_reason": priority_reason}


def get_pending_feedback(modality: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    The human-review queue: unverified feedback, highest priority
    first. Pass modality to see only one modality's queue.
    """
    if modality is not None:
        _require_valid_modality(modality)

    query = "SELECT * FROM feedback WHERE verified = 0"
    params: tuple = ()
    if modality is not None:
        query += " AND modality = ?"
        params = (modality,)
    query += " ORDER BY priority_score DESC, submitted_at ASC"

    with get_connection() as conn:
        return [dict(row) for row in conn.execute(query, params).fetchall()]


def update_case_combined_explanation(case_id: int, combined_explanation: str) -> None:
    """
    Adds/overwrites just the "combined_explanation" key inside an
    existing case's explanation_json — the ONE narrative that
    synthesizes a primary case's own explanations together with every
    case linked to it (see llm.explanation_engine.ExplanationEngine.
    combine_family()). Called after a case's own linked sub-cases have
    all been created, since a combined explanation can't be written
    before they exist — record_case() itself has no reason to know
    about this field at creation time.

    Merges into whatever explanation_json already has (the per-
    modality and original overall_explanation fields stay exactly as
    they were) rather than replacing it outright, since this only ever
    adds one new field alongside what's already there.
    """
    with get_connection() as conn:
        row = conn.execute("SELECT explanation_json FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        if row is None:
            raise ValueError(f"No case with case_id={case_id}")
        existing = json.loads(row["explanation_json"]) if row["explanation_json"] else {}
        existing["combined_explanation"] = combined_explanation
        conn.execute(
            "UPDATE cases SET explanation_json = ? WHERE case_id = ?",
            (json.dumps(existing), case_id),
        )
        conn.commit()


def get_linked_cases(parent_case_id: int) -> List[Dict[str, Any]]:
    """Every case that was extracted from this one — a second URL
    found in an email's text, an extra attachment, etc. (see
    artifact_extraction/process_embedded_documents.py). Lightweight
    columns only, same as list_recent_cases(); use get_case() for full
    detail on a specific one."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT case_id, created_at, available_modalities, overall_verdict, overall_trust_score, "
            "website_url, document_path, audio_path "
            "FROM cases WHERE extracted_from_case_id = ? ORDER BY case_id",
            (parent_case_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def list_recent_cases(limit: int = 20) -> List[Dict[str, Any]]:
    """The most recently recorded cases, newest first — lightweight
    columns only (not the JSON blobs; use get_case() for full detail
    once a specific one is picked). For building a picker, e.g. a
    human choosing which case to submit feedback against, without
    needing to write raw SQL."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT case_id, created_at, available_modalities, overall_verdict, overall_trust_score "
            "FROM cases ORDER BY case_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_case(case_id: int) -> Optional[Dict[str, Any]]:
    """
    One case's full row, with its three JSON blob columns (haeg_json,
    trust_score_json, explanation_json) parsed back into plain
    dicts/lists rather than left as raw text — for anything that needs
    to show a case's context (raw input, evidence, explanation)
    alongside a piece of feedback, e.g. a human-review tool. Returns
    None if no case exists with that ID.
    """
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
    if row is None:
        return None
    row = dict(row)
    row["haeg_json"] = json.loads(row["haeg_json"])
    row["trust_score_json"] = json.loads(row["trust_score_json"]) if row["trust_score_json"] else None
    row["explanation_json"] = json.loads(row["explanation_json"]) if row["explanation_json"] else None
    return row


def get_modality_prediction(case_id: int, modality: str) -> Optional[Dict[str, Any]]:
    """{"prediction": ..., "confidence": ...} for one modality within a
    case, or None if that modality isn't part of the case."""
    _require_valid_modality(modality)
    with get_connection() as conn:
        row = conn.execute(
            "SELECT prediction, confidence FROM modality_predictions WHERE case_id = ? AND modality = ?",
            (case_id, modality),
        ).fetchone()
    return dict(row) if row else None


def _website_feature_label_to_key(label: str) -> str:
    """
    Reverses level1_builder.py's website feature label construction
    (key.replace('_', ' ').title()) back to the INTERNAL feature dict
    key used at inference time, e.g. "Digit Ratio Url" ->
    "digit_ratio_url" — then translates THAT to the name the real
    training spreadsheet actually uses, via configs/website_config.py's
    own RAW_COLUMN_ALIASES (a raw_name -> internal_name mapping, used
    the OTHER direction here).

    This second step is not optional. Confirmed as a real, live bug by
    inspecting an actual merged file: 6 of the 17 features use a
    genuinely different name in the real spreadsheet than the internal
    feature dict does (e.g. the internal key is "digit_ratio_url", but
    the real column is "ratio_digits_url" — word order swapped, not
    just a casing difference). Using the internal name alone, as this
    function did before, created 6 spurious duplicate columns in the
    real training file while the 6 real columns sat empty (NaN) for
    every newly merged row — exactly the kind of silent corruption this
    whole canonical-mapping effort exists to prevent.
    """
    internal_key = label.lower().replace(" ", "_")
    from EMDTS.configs.website_config import RAW_COLUMN_ALIASES
    raw_name_by_internal_key = {internal: raw for raw, internal in RAW_COLUMN_ALIASES.items()}
    return raw_name_by_internal_key.get(internal_key, internal_key)


def _sanitize_label_for_folder(label: str) -> str:
    """A verified_label is free-text a human reviewer typed — keeps it
    from becoming a broken or unsafe folder name (path separators,
    leading/trailing whitespace) without rejecting normal category
    names like "Safe" or "Real"."""
    cleaned = re.sub(r"[^\w\s-]", "", label).strip()
    return cleaned or "unspecified"


# --------------------------------------------------------------------------
# Canonical label mapping — a reviewer naturally types whatever
# vocabulary they SEE (the model's own prediction: "Legitimate", "Safe",
# "Real"...), but each modality's REAL training data uses its own,
# different vocabulary. Confirmed directly against the real project
# (not assumed):
#   document: folder names "Benign"/"Malicious" (+ a format suffix,
#             e.g. "Benign_HTML", "Malicious_PDF" — see configs/
#             document_config.py's BENIGN_DIRS/MALICIOUS_DIRS, imported
#             directly below so this can never silently drift out of
#             sync with the real config)
#   voice:    lowercase folder names "real"/"fake"
#             (configs/voice_config.py: RAW_LABEL_MAP = {0: "Real", 1: "Fake"},
#             but the folders themselves are PROTOTYPE_REAL_DIR/
#             PROTOTYPE_FAKE_DIR — lowercase, confirmed against the
#             real dataset)
#   email:    numeric 0/1, not a string at all
#             (configs/email_config.py: RAW_LABEL_MAP = {0: "Legitimate", 1: "Phishing"})
#   website:  lowercase string "legitimate"/"phishing"
#             (configs/website_config.py: LABEL_COLUMN's own values)
# Without this, retraining_data/ preserved whatever text a reviewer
# typed verbatim — reads naturally, but doesn't actually match what
# each module's training script expects to find on disk.
# --------------------------------------------------------------------------

_SAFE_LABEL_SYNONYMS = {
    "legitimate", "safe", "benign", "real", "trustworthy", "clean",
    "genuine", "authentic", "ham", "not malicious", "not phishing", "not fake",
}
_RISKY_LABEL_SYNONYMS = {
    "phishing", "malicious", "fake", "risky", "unsafe", "deepfake",
    "spam", "spoofed", "forged", "not safe", "not legitimate", "not real",
}

_DOCUMENT_EXTENSION_TO_FORMAT_KEY = {
    ".doc": "word", ".docx": "word",
    ".xls": "excel", ".xlsx": "excel",
    ".html": "html", ".htm": "html",
    ".pdf": "pdf",
}


def _normalize_to_binary_class(label: str) -> Optional[str]:
    """Maps a reviewer-typed label to "safe" or "risky" via an explicit
    synonym match — case-insensitive, exact match against a known list,
    deliberately NOT fuzzy/NLP matching. Silently guessing wrong on
    something this consequential (what a model gets retrained to
    believe) is worse than just not filing it. Returns None when the
    label doesn't match anything recognized."""
    cleaned = label.strip().lower()
    if cleaned in _SAFE_LABEL_SYNONYMS:
        return "safe"
    if cleaned in _RISKY_LABEL_SYNONYMS:
        return "risky"
    return None


def _canonical_label_for_modality(
    modality: str, verified_label: str, source_path: Optional[str] = None
):
    """
    The EXACT label/folder-name value this modality's real training
    data expects for verified_label, or None if it couldn't be
    determined (unrecognized label text, or — for document specifically
    — an unrecognized file extension, since document's folder name
    depends on format as well as safe/risky). Callers should skip
    filing entirely (with a clear message) rather than fall back to the
    raw, un-mapped label — that fallback is exactly the mismatch this
    function exists to prevent.
    """
    binary_class = _normalize_to_binary_class(verified_label)
    if binary_class is None:
        return None

    if modality == "email":
        return 0 if binary_class == "safe" else 1

    if modality == "voice":
        return "real" if binary_class == "safe" else "fake"

    if modality == "website":
        # Also used for the screenshot subfolder — the Screenshot Model's
        # own class-folder naming isn't independently confirmed the way
        # the other three are, but sharing the URL model's confirmed
        # "legitimate"/"phishing" convention is the most reasonable
        # assumption, since both predict the same underlying distinction.
        return "legitimate" if binary_class == "safe" else "phishing"

    if modality == "document":
        if source_path is None:
            return None
        format_key = _DOCUMENT_EXTENSION_TO_FORMAT_KEY.get(os.path.splitext(source_path)[1].lower())
        if format_key is None:
            return None
        from EMDTS.configs.document_config import BENIGN_DIRS, MALICIOUS_DIRS
        target_dirs = BENIGN_DIRS if binary_class == "safe" else MALICIOUS_DIRS
        return os.path.basename(target_dirs[format_key])

    return None


def _append_csv_row(csv_path: str, row: Dict[str, Any]) -> None:
    """
    Appends one row to a CSV, creating it (with a header) on first use.
    Reads the EXISTING header from the file when it already exists,
    rather than deriving fieldnames fresh from just this row each time
    — keeps every row in the file aligned to the same columns even if
    a future row's dict happens to build its keys in a different order.
    Same BOM/newline handling as llm/test_explanation_engine.py's own
    CSV logging (Excel needs the BOM to reliably detect UTF-8 on
    Windows; newline="" is the csv module's own documented requirement).
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_is_new = not os.path.exists(csv_path)

    if file_is_new:
        fieldnames = list(row.keys())
    else:
        with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
            fieldnames = next(csv.reader(f))

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        if file_is_new:
            f.write("\ufeff")
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if file_is_new:
            writer.writeheader()
        writer.writerow(row)


def _file_verified_case_for_retraining(
    conn, case_id: int, modality: str, verified_label: str, retraining_data_dir: Optional[str] = None
) -> Optional[str]:
    """
    Files one case's raw input into retraining_data_dir (defaults to
    configs.feedback_config.RETRAINING_DATA_DIR when not given),
    organized to match how this project's real training datasets are
    actually structured — called from inside verify_feedback(), and
    ONLY from there: this must never run against a model's own
    (possibly wrong) original prediction, only a reviewer-verified
    label, or it would be filing disputed cases under the very verdict
    that was disputed in the first place.

    Returns the path filed to, or None if this case has no raw input
    stored for this modality (e.g. an older case recorded before raw-
    input storage existed, or record_case() simply wasn't given one) —
    silently skipped rather than filing something misleading.
    """
    row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
    if row is None:
        return None
    row = dict(row)
    base_dir = retraining_data_dir or feedback_config.RETRAINING_DATA_DIR

    if modality == "website":
        if row["website_url"] is None:
            return None
        canonical_label = _canonical_label_for_modality("website", verified_label)
        if canonical_label is None:
            print(
                f"WARNING: verified_label {verified_label!r} for feedback on case {case_id} "
                f"(website) isn't a recognized safe/risky label — not filed for retraining. "
                f"Use a label like 'Legitimate' or 'Phishing'.",
                file=sys.stderr,
            )
            return None

        haeg_result = json.loads(row["haeg_json"])
        website_nodes = haeg_result.get("level1", {}).get("website", {}).get("nodes", [])
        features = {
            _website_feature_label_to_key(n["label"]): n["value"]
            for n in website_nodes if n["node_type"] == "feature"
        }
        csv_path = os.path.join(base_dir, "website", "features.csv")
        _append_csv_row(csv_path, {"case_id": case_id, "url": row["website_url"], **features, "label": canonical_label})

        # Screenshot, when this case's website analysis was run with
        # keep_screenshot=True — filed into a label subfolder, same
        # convention as document/voice, since the Screenshot Model is
        # itself a labeled-image classifier (MobileNetV2), trained the
        # same shape as document/voice's own datasets are.
        screenshot_source = row["website_screenshot_path"]
        if screenshot_source and os.path.exists(screenshot_source):
            screenshot_dir = os.path.join(base_dir, "website", "screenshots", canonical_label)
            os.makedirs(screenshot_dir, exist_ok=True)
            screenshot_dest = os.path.join(screenshot_dir, f"case_{case_id}{os.path.splitext(screenshot_source)[1]}")
            shutil.copy2(screenshot_source, screenshot_dest)

        return csv_path

    if modality == "email":
        if row["email_subject"] is None and row["email_body"] is None:
            return None
        canonical_label = _canonical_label_for_modality("email", verified_label)
        if canonical_label is None:
            print(
                f"WARNING: verified_label {verified_label!r} for feedback on case {case_id} "
                f"(email) isn't a recognized safe/risky label — not filed for retraining. "
                f"Use a label like 'Legitimate' or 'Phishing'.",
                file=sys.stderr,
            )
            return None

        csv_path = os.path.join(base_dir, "email", "dataset.csv")
        _append_csv_row(csv_path, {
            "case_id": case_id, "subject": row["email_subject"] or "",
            "body": row["email_body"] or "", "label": canonical_label,
        })
        return csv_path

    if modality in ("document", "voice"):
        source_path = row["document_path"] if modality == "document" else row["audio_path"]
        if not source_path or not os.path.exists(source_path):
            return None

        canonical_label = _canonical_label_for_modality(modality, verified_label, source_path=source_path)
        if canonical_label is None:
            reason = (
                "isn't a recognized safe/risky label"
                if _normalize_to_binary_class(verified_label) is None
                else f"has an unrecognized file extension ({os.path.splitext(source_path)[1]!r})"
            )
            print(
                f"WARNING: verified_label {verified_label!r} for feedback on case {case_id} "
                f"({modality}) {reason} — not filed for retraining.",
                file=sys.stderr,
            )
            return None

        label_dir = os.path.join(base_dir, modality, canonical_label)
        os.makedirs(label_dir, exist_ok=True)
        dest_path = os.path.join(label_dir, f"case_{case_id}{os.path.splitext(source_path)[1]}")
        shutil.copy2(source_path, dest_path)
        return dest_path

    return None


def verify_feedback(
    feedback_id: int, verified_label: str, verified_by: str, retraining_data_dir: Optional[str] = None
) -> Dict[str, Any]:
    """
    Records a human reviewer's confirmed correct label for one piece of
    feedback. This is the ONLY thing that makes feedback count toward
    the retraining trigger — submitting feedback alone never does.

    Args:
        feedback_id: from a prior submit_feedback() call.
        verified_label: the reviewer's confirmed correct label.
        verified_by: identifier for who verified this.
        retraining_data_dir: override for where the raw input gets
            filed (see configs.feedback_config.RETRAINING_DATA_DIR).
            Leave this as None for any REAL verification — filing goes
            to the shared, real retraining_data directory, same as
            every other verified case. Only pass something here to
            isolate a run's output somewhere else entirely, e.g. an
            automated test's own throwaway demo directory, so its
            placeholder-labeled data never lands in the same folders
            real reviewed cases go into (confirmed as a real, live
            problem: test_everything_new.py's own auto-verify demo,
            with no isolation, put a "test verification" label
            straight into the same document/ folder a real reviewer's
            actual "Safe"/"Malicious" labels go into).

    Returns:
        {
            "modality": str,
            "retraining_triggered": bool,
            "verified_feedback_count_since_last_trigger": int,
            "threshold": int,
            "filed_to": str or None,   # where the raw input was filed
                                        # for retraining (a CSV path for
                                        # website/email, a label
                                        # subfolder path for document/
                                        # voice), or None if this case
                                        # has no raw input stored to file
        }

    Raises:
        ValueError: no feedback with that ID, or it's already verified.
    """
    with get_connection() as conn:
        row = conn.execute("SELECT case_id, modality, verified FROM feedback WHERE feedback_id = ?", (feedback_id,)).fetchone()
        if row is None:
            raise ValueError(f"No feedback with feedback_id={feedback_id}")
        if row["verified"]:
            raise ValueError(f"Feedback {feedback_id} was already verified.")
        modality = row["modality"]
        case_id = row["case_id"]

        conn.execute(
            "UPDATE feedback SET verified = 1, verified_label = ?, verified_by = ?, verified_at = ? WHERE feedback_id = ?",
            (verified_label, verified_by, _now(), feedback_id),
        )

        filed_to = _file_verified_case_for_retraining(conn, case_id, modality, verified_label, retraining_data_dir)

        pending = conn.execute(
            "SELECT feedback_id FROM feedback WHERE modality = ? AND verified = 1 AND counted_toward_retraining = 0",
            (modality,),
        ).fetchall()
        count = len(pending)
        threshold = feedback_config.RETRAINING_THRESHOLD
        triggered = count >= threshold

        if triggered:
            conn.execute(
                "INSERT INTO retraining_events (modality, triggered_at, verified_feedback_count, threshold_used) VALUES (?, ?, ?, ?)",
                (modality, _now(), count, threshold),
            )
            # Mark these as consumed so the NEXT threshold crossing counts
            # only newly-verified feedback since this event, not the same
            # rows again — without this, every verification after the
            # first crossing would re-trigger.
            conn.executemany(
                "UPDATE feedback SET counted_toward_retraining = 1 WHERE feedback_id = ?",
                [(r["feedback_id"],) for r in pending],
            )

        return {
            "modality": modality,
            "retraining_triggered": triggered,
            "filed_to": filed_to,
            "verified_feedback_count_since_last_trigger": count,
            "threshold": threshold,
        }


def get_retraining_status(modality: str) -> Dict[str, Any]:
    """Current standing for one modality: how much verified,
    not-yet-consumed feedback it has against the threshold, and its
    most recent triggered retraining event, if any."""
    _require_valid_modality(modality)

    with get_connection() as conn:
        count = conn.execute(
            "SELECT COUNT(*) AS c FROM feedback WHERE modality = ? AND verified = 1 AND counted_toward_retraining = 0",
            (modality,),
        ).fetchone()["c"]
        last_event = conn.execute(
            "SELECT * FROM retraining_events WHERE modality = ? ORDER BY triggered_at DESC LIMIT 1",
            (modality,),
        ).fetchone()

    return {
        "modality": modality,
        "verified_feedback_count_since_last_trigger": count,
        "threshold": feedback_config.RETRAINING_THRESHOLD,
        "last_retraining_event": dict(last_event) if last_event else None,
    }


# --------------------------------------------------------------------------
# Historical case retrieval
# --------------------------------------------------------------------------

def find_similar_cases(
    available_modalities: List[str],
    overall_verdict: str,
    overall_trust_score: Optional[float] = None,
    limit: int = feedback_config.DEFAULT_SIMILAR_CASE_LIMIT,
    tolerance: float = feedback_config.DEFAULT_TRUST_SCORE_TOLERANCE,
) -> List[Dict[str, Any]]:
    """
    Finds past cases with the same modality set and the same overall
    verdict, closest in trust score when one is available for
    comparison — plain structured matching, not embedding similarity.
    Deliberate: this is meant to be an EXPLAINABLE match ("this matched
    because both are website+email, both flagged Risk, and their trust
    scores were within N points"), which an opaque similarity score
    would work against, given the whole point of this project.

    Args:
        available_modalities: the current case's modality set.
        overall_verdict: the current case's overall verdict.
        overall_trust_score: the current case's trust score (0-100),
            if known. When None, results are ordered by recency instead
            of trust-score closeness.
        limit: max cases to return.
        tolerance: how many points apart two trust scores can be and
            still count as similar.

    Returns:
        A list of case rows (as dicts), closest/most recent first.
    """
    modalities_key = json.dumps(sorted(available_modalities))

    with get_connection() as conn:
        if overall_trust_score is not None:
            rows = conn.execute(
                """SELECT * FROM cases
                   WHERE available_modalities = ? AND overall_verdict = ?
                     AND overall_trust_score IS NOT NULL
                     AND ABS(overall_trust_score - ?) <= ?
                   ORDER BY ABS(overall_trust_score - ?) ASC
                   LIMIT ?""",
                (modalities_key, overall_verdict, overall_trust_score, tolerance, overall_trust_score, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT * FROM cases
                   WHERE available_modalities = ? AND overall_verdict = ?
                   ORDER BY created_at DESC
                   LIMIT ?""",
                (modalities_key, overall_verdict, limit),
            ).fetchall()

    return [dict(row) for row in rows]


# --------------------------------------------------------------------------
# Retraining export — this is what actually closes the loop between
# "someone disputed a prediction" and "that dispute becomes a new
# labeled training example". record_case()/verify_feedback() alone
# only tell you THAT a modality has enough verified disagreement to be
# worth retraining (see get_retraining_status()) — they don't hand
# back anything to retrain WITH. This does.
# --------------------------------------------------------------------------

_MODALITY_INPUT_COLUMNS = {
    "website": ["website_url"],
    "email": ["email_subject", "email_body"],
    "document": ["document_path"],
    "voice": ["audio_path"],
}


def export_verified_feedback_for_retraining(modality: str, only_uncounted: bool = True) -> List[Dict[str, Any]]:
    """
    Returns verified feedback for one modality as (raw input, correct
    label) pairs — the actual shape needed to add to that modality's
    training dataset, not the derived-evidence shape HAEG stores.

    Args:
        modality: which modality's verified feedback to export.
        only_uncounted: when True (the default), only returns feedback
            not yet consumed by a previous retraining_events trigger
            (counted_toward_retraining = 0) — the same feedback used
            in one retraining run shouldn't silently reappear in the
            next export too. Pass False to export the full verified
            history regardless of prior triggers (e.g. for a one-off
            audit, or rebuilding a training set from scratch).

    Returns:
        A list of:
            {
                "feedback_id": int,
                "case_id": int,
                "input": {...modality-specific — see below...},
                "verified_label": str,
                "verified_by": str,
                "verified_at": ISO-8601 string,
            }
        "input" is {"url": str} for website; {"subject": str, "body": str}
        for email; {"file_path": str} for document and voice (a path
        into configs.feedback_config.RAW_INPUTS_DIR — the repository's
        own persistent copy, not wherever the original file used to
        live). A case recorded WITHOUT the corresponding raw input
        (e.g. record_case() called without document_path for a case
        that includes Document) is skipped — there being nothing to
        actually retrain on for that entry is silent data loss
        otherwise, so it's left out here rather than returned with an
        empty/misleading "input".
    """
    _require_valid_modality(modality)
    input_columns = _MODALITY_INPUT_COLUMNS[modality]

    query = (
        f"SELECT f.feedback_id, f.case_id, f.verified_label, f.verified_by, f.verified_at, "
        f"{', '.join('c.' + col for col in input_columns)} "
        f"FROM feedback f JOIN cases c ON f.case_id = c.case_id "
        f"WHERE f.modality = ? AND f.verified = 1"
    )
    params = [modality]
    if only_uncounted:
        query += " AND f.counted_toward_retraining = 0"

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()

    results = []
    for row in rows:
        row = dict(row)
        if any(row[col] is None for col in input_columns):
            continue  # no raw input was stored for this case — nothing to retrain on, skip rather than mislead

        if modality == "website":
            input_data = {"url": row["website_url"]}
            if row.get("website_screenshot_path"):
                input_data["screenshot_path"] = row["website_screenshot_path"]
        elif modality == "email":
            input_data = {"subject": row["email_subject"], "body": row["email_body"]}
        else:
            input_data = {"file_path": row["document_path" if modality == "document" else "audio_path"]}

        results.append({
            "feedback_id": row["feedback_id"],
            "case_id": row["case_id"],
            "input": input_data,
            "verified_label": row["verified_label"],
            "verified_by": row["verified_by"],
            "verified_at": row["verified_at"],
        })
    return results
