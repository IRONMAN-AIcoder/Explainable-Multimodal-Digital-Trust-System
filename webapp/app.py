"""
webapp/app.py

The Flask web application — the first real user-facing interface for
this whole project. Every route here is a thin wrapper: it collects
whatever the browser submitted, hands it straight to EMDTS.main.
analyze() (unchanged, exactly as tested all session), and renders
whatever comes back. No prediction logic, no HAEG logic, nothing
duplicated here — this file only translates HTTP requests into
analyze() / feedback.repository calls and renders the result.

Pages:
    /                     Home
    /analyze              the unified analysis form — paste/upload
                           anything, in any combination (confirmed
                           this is the wanted design over 4 separate
                           per-modality pages) -> POST -> redirects to
                           /results/<case_id>
    /results/<case_id>    what analyze() produced for one case
    /review               cases available for human review — reuses
                           feedback.repository.list_recent_cases()
                           directly, nothing new needed for "browse
                           cases"
    /review/<case_id>     pick the correct label for each modality
                           present in one case, from a FIXED set of
                           options per modality (not free text — a
                           dropdown can't produce an unrecognized
                           label, so there's nothing to canonicalize
                           here) -> POST submits BOTH submit_feedback()
                           and verify_feedback() in one step per
                           modality, so a reviewer's single action
                           becomes a verified, retraining-eligible
                           label. There's no visible "dispute" step in
                           this UI even though submit_feedback() is
                           still called first internally — that's what
                           verify_feedback() actually operates on, and
                           neither function needed to change to support
                           this.

Usage:
    python EMDTS/webapp/app.py
Then open http://127.0.0.1:5000 in a browser.
"""

import os
import re
import shutil
import sys
import tempfile
import uuid

from flask import Flask, redirect, render_template, request, url_for

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200MB — generous for a document/audio upload


@app.template_filter("basename")
def _basename_filter(path):
    """document_path/audio_path are full filesystem paths (e.g.
    .../feedback_raw_inputs/case_15/document.html) — not meaningful to
    show a person directly. Templates use this to show just the
    filename."""
    return os.path.basename(path) if path else path

# Confirmed exact label sets this session, from real prediction output
# and each modality's own RAW_LABEL_MAP — not guessed. A dropdown using
# exactly these means a reviewer can never submit an unrecognized label.
LABEL_OPTIONS = {
    "document": ["Safe", "Malicious"],
    "email": ["Legitimate", "Phishing"],
    "voice": ["Real", "Fake"],
    "website": ["Legitimate", "Phishing"],
}

MODALITY_DISPLAY_NAMES = {
    "document": "Document",
    "email": "Email",
    "voice": "Voice",
    "website": "Website",
}


def _save_upload(file_storage, upload_dir):
    """Saves an uploaded file to a temp location, returning its path —
    or None if no file was actually chosen (an empty file input still
    arrives as a FileStorage with an empty filename, not as None)."""
    if file_storage is None or file_storage.filename == "":
        return None
    ext = os.path.splitext(file_storage.filename)[1]
    # Keep the person's ORIGINAL file name (sanitized for the filesystem,
    # extension untouched) instead of renaming to a random hex — it's what
    # the results page and the combined LLM explanation show for this
    # file later. Uniqueness comes from a per-upload subfolder rather than
    # the file name, so two uploads both called "scan.pdf" can't collide.
    upload_subdir = os.path.join(upload_dir, uuid.uuid4().hex)
    os.makedirs(upload_subdir)
    safe_name = fit_filename(upload_subdir, file_storage.filename, fallback=f"upload{ext}")
    path = os.path.join(upload_subdir, safe_name)
    file_storage.save(path)
    return path


# --------------------------------------------------------------------
# One-input auto-classification: files are classified by extension
# (deterministic, confirmed against configs/document_config.py's own
# FORMAT_EXTENSIONS — no guessing), pasted text by shape. Deliberately
# lives here in the web layer, not in adaptive_input_manager itself —
# process_input() takes explicit, labeled parameters on purpose (that's
# what makes it usable from a script or a future non-web caller without
# ANY of this guessing); this classification is purely a convenience
# for a single free-form web input, layered in front of it.
# --------------------------------------------------------------------

_URL_ONLY_PATTERN = re.compile(r"^https?://\S+$")
_HTML_TAG_PATTERN = re.compile(r"<\s*(html|body|div|p|span|a|table|script)\b", re.IGNORECASE)
_SUBJECT_LINE_PATTERN = re.compile(r"^subject:\s*(.+?)\n(.*)", re.IGNORECASE | re.DOTALL)

# configs/voice_config.py is the single source of truth for this list —
# adaptive_input_manager/input_manager.py and
# artifact_extraction/extract_artifacts.py import the same tuple.
from EMDTS.configs.voice_config import SUPPORTED_AUDIO_EXTENSIONS as _AUDIO_EXTENSIONS
from EMDTS.common.filename_utils import fit_filename

_DOCUMENT_EXTENSIONS = None  # populated on first use, from the real config


def _document_extensions():
    global _DOCUMENT_EXTENSIONS
    if _DOCUMENT_EXTENSIONS is None:
        from EMDTS.configs.document_config import FORMAT_EXTENSIONS

        _DOCUMENT_EXTENSIONS = tuple(ext for exts in FORMAT_EXTENSIONS.values() for ext in exts)
    return _DOCUMENT_EXTENSIONS


def _classify_pasted_text(text):
    """
    'url' if the WHOLE thing is nothing but a bare URL; 'document' if
    it contains recognizable HTML markup; otherwise 'email' — plain
    pasted prose most naturally maps to "I have some suspicious text,
    is this a phishing email?", the single most common real-world
    reason to paste raw text. A URL WITH surrounding prose ("check
    this out: https://...") deliberately falls to 'email', not 'url'
    — main.analyze()'s existing URL-discovery logic already finds a
    URL inside email text on its own, so this doesn't need its own
    special case for that shape; it fully reuses what's already there.
    """
    stripped = text.strip()
    if _URL_ONLY_PATTERN.match(stripped):
        return "url"
    if _HTML_TAG_PATTERN.search(stripped):
        return "document"
    return "email"


def _extract_subject(text):
    """A leading 'Subject: ...' line, if present (common when someone
    copy-pastes an email that still has its own header line) — else no
    subject, the whole text is the body."""
    stripped = text.strip()
    m = _SUBJECT_LINE_PATTERN.match(stripped)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return None, stripped


def _classify_uploaded_file(filename):
    """'email', 'document', or 'voice' by extension — or None for an
    unrecognized one, so the caller can report it clearly rather than
    silently drop it."""
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".eml":
        return "email"
    if ext in _document_extensions():
        return "document"
    if ext in _AUDIO_EXTENSIONS:
        return "voice"
    return None


def _build_analyze_kwargs(text_blocks, file_storages, upload_dir, saved_paths):
    """
    Classifies every pasted-text block and every uploaded file, and
    builds the kwargs dict for main.analyze() — or returns a list of
    problems (same shape as InputValidationError.problems) if two
    inputs classify to the same slot, since main.analyze() can only
    take one of each. Reported clearly rather than silently letting
    one silently overwrite the other.
    """
    problems = []
    slots = {}  # modality -> a short description, for conflict messages

    kwargs = {}

    def _claim(modality, description):
        if modality in slots:
            problems.append(
                f"Both {slots[modality]!r} and {description!r} look like {modality} input — "
                f"only one {modality} input can be analyzed per submission."
            )
            return False
        slots[modality] = description
        return True

    for text in text_blocks:
        if not text or not text.strip():
            continue
        kind = _classify_pasted_text(text)
        if kind == "url":
            if _claim("website", text.strip()[:60]):
                kwargs["url"] = text.strip()
        elif kind == "document":
            if _claim("document", text.strip()[:60]):
                kwargs["document_html_content"] = text
        else:
            if _claim("email", text.strip()[:60]):
                subject, body = _extract_subject(text)
                kwargs["email_subject"] = subject
                kwargs["email_body"] = body

    for file_storage in file_storages:
        if file_storage is None or file_storage.filename == "":
            continue
        modality = _classify_uploaded_file(file_storage.filename)
        if modality is None:
            problems.append(
                f"{file_storage.filename!r} has an unrecognized file type. "
                f"Supported: .eml (email), {', '.join(_document_extensions())} (document), "
                f"or a common audio format (voice)."
            )
            continue
        if not _claim(modality, file_storage.filename):
            continue
        path = _save_upload(file_storage, upload_dir)
        saved_paths.append(path)
        if modality == "email":
            kwargs["email_eml_path"] = path
        elif modality == "document":
            kwargs["document_path"] = path
        elif modality == "voice":
            kwargs["audio_path"] = path

    return kwargs, problems


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/analyze", methods=["GET", "POST"])
def analyze_page():
    if request.method == "GET":
        return render_template("analyze.html")

    from EMDTS.adaptive_input_manager.input_manager import InputValidationError
    import EMDTS.main as main

    upload_dir = tempfile.mkdtemp(prefix="emdts_webapp_")
    saved_paths = []

    try:
        text_blocks = [t for t in request.form.getlist("text_input") if t.strip()]
        file_storages = request.files.getlist("file_input")

        kwargs, problems = _build_analyze_kwargs(text_blocks, file_storages, upload_dir, saved_paths)
        if problems:
            return render_template("analyze.html", errors=problems)

        try:
            # keep_website_screenshot=True so a screenshot gets persisted
            # for EVERY analysis that has one, the same unconditional way
            # document_path/audio_path already are (record_case() always
            # keeps raw input, regardless of whether it's later reviewed) —
            # main.analyze()'s own default is False since it's a general-
            # purpose function other callers use too, but the webapp is
            # exactly the caller that should opt in: without a screenshot
            # ever being kept, there's nothing for a later review or
            # retraining merge to work with, no matter how correct that
            # downstream logic is.
            result = main.analyze(**kwargs, keep_website_screenshot=True)
        except InputValidationError as e:
            return render_template("analyze.html", errors=e.problems)

        return redirect(url_for("results_page", case_id=result["case_id"]))
    finally:
        # Each upload now lives in its own subfolder of upload_dir (see
        # _save_upload), so removing just the files and then rmdir()-ing
        # upload_dir would fail on the leftover subfolders — remove the
        # whole temp tree instead. Everything in it is this request's own
        # throwaway copy; record_case() already made its permanent one.
        shutil.rmtree(upload_dir, ignore_errors=True)


def _input_descriptions(case):
    """What was actually analyzed for each modality present in this
    case — a URL, an email subject, a filename — so a results/review
    page can show what's being judged, not just which modality it was.
    document_path/audio_path point at internal filesystem paths, so
    only their basename is shown."""
    return {
        "website": case.get("website_url"),
        "email": case.get("email_subject") or "(no subject)",
        "document": os.path.basename(case["document_path"]) if case.get("document_path") else None,
        "voice": os.path.basename(case["audio_path"]) if case.get("audio_path") else None,
    }


_MODALITY_DISPLAY_ORDER = ["document", "email", "website", "voice"]


def _grouped_modality_view(case, linked_cases):
    """
    One entry per (case, modality) pair, GROUPED by modality type
    across the primary case and every case linked to it — so every
    website found (the primary one plus every extra link) shows
    together in one place, instead of the primary's website sitting in
    one card and each linked one repeated in a separate "also found"
    block per case. A linked case's modality that's the SAME document/
    email the primary already has (its paired_with) is skipped here —
    that one's already represented once, from the primary case itself.

    Returns: {modality: [{"case_id", "prediction", "confidence",
    "input", "explanation"}, ...]}, only for modalities with at least
    one entry, in _MODALITY_DISPLAY_ORDER.
    """
    groups = {m: [] for m in _MODALITY_DISPLAY_ORDER}

    def _add(c, modality):
        breakdown = (c.get("trust_score_json") or {}).get("modality_breakdown", {}).get(modality)
        explanations = c.get("explanation_json") or {}
        groups[modality].append({
            "case_id": c["case_id"],
            "prediction": breakdown["prediction"] if breakdown else None,
            "confidence": breakdown["confidence"] if breakdown else None,
            "input": _input_descriptions(c).get(modality),
            "explanation": explanations.get(f"{modality}_explanation"),
        })

    for modality in case["haeg_json"]["available_modalities"]:
        _add(case, modality)
    for linked in linked_cases:
        paired_with = linked["haeg_json"].get("_paired_with")
        for modality in linked["haeg_json"]["available_modalities"]:
            if modality == paired_with:
                continue
            _add(linked, modality)

    return {m: entries for m, entries in groups.items() if entries}


@app.route("/results/<int:case_id>")
def results_page(case_id):
    from EMDTS.feedback import repository as fb

    case = fb.get_case(case_id)
    if case is None:
        return render_template("not_found.html", case_id=case_id), 404

    # get_linked_cases() only returns lightweight columns (for a quick
    # list) — get_case() is called for each one too, since the full
    # haeg_json/trust_score_json/explanation_json is what
    # _grouped_modality_view() needs. Linked cases are typically few
    # (a handful of extra URLs/attachments at most), so fetching each
    # one individually isn't a real cost here.
    linked_case_summaries = fb.get_linked_cases(case_id)
    linked_cases = [fb.get_case(s["case_id"]) for s in linked_case_summaries]

    explanation_json = case.get("explanation_json") or {}
    # The combined narrative (see ExplanationEngine.combine_family())
    # when one was generated — covers the primary case together with
    # everything linked to it. Falls back to the primary case's own
    # overall_explanation when there's nothing to combine (no linked
    # cases) or the combining call itself failed/was skipped, so the
    # page always has SOME final explanation rather than an empty one.
    final_explanation = explanation_json.get("combined_explanation") or explanation_json.get("overall_explanation")

    return render_template(
        "results.html",
        case=case,
        modality_display_names=MODALITY_DISPLAY_NAMES,
        modality_groups=_grouped_modality_view(case, linked_cases),
        final_explanation=final_explanation,
    )


@app.route("/retraining")
def retraining_status_page():
    """
    Read-only status: how much verified feedback each modality has
    accumulated toward its retraining threshold, and its last
    retraining event, if any. Deliberately NOT a "trigger retraining"
    button — a real Kaggle run takes 20-30 minutes, which a web
    request has no good way to sit through, so this shows the exact
    terminal command to run instead, once a modality is actually
    ready. This is the web equivalent of feedback/check_retraining_
    status.py's own read-only output — same underlying data, same
    "detect and surface, don't act automatically" scope.
    """
    from EMDTS.feedback import repository as fb

    statuses = []
    for modality in sorted(fb.VALID_MODALITIES):
        status = fb.get_retraining_status(modality)
        status["ready"] = status["verified_feedback_count_since_last_trigger"] >= status["threshold"]
        statuses.append(status)

    return render_template(
        "retraining.html",
        statuses=statuses,
        modality_display_names=MODALITY_DISPLAY_NAMES,
    )


@app.route("/review")
def review_list_page():
    import json

    from EMDTS.feedback import repository as fb

    cases = fb.list_recent_cases(limit=50)
    for case in cases:
        case["modalities"] = json.loads(case["available_modalities"])
    return render_template("review_list.html", cases=cases, modality_display_names=MODALITY_DISPLAY_NAMES)


@app.route("/review/<int:case_id>", methods=["GET", "POST"])
def review_detail_page(case_id):
    from EMDTS.feedback import repository as fb

    case = fb.get_case(case_id)
    if case is None:
        return render_template("not_found.html", case_id=case_id), 404

    # Every case reviewable from this one page: the primary case PLUS
    # every case linked to it (an extra URL/attachment found inside
    # it) — a case with 3 discovered links otherwise means visiting 3
    # separate /review/<id> pages to label all of them, which is
    # exactly the gap this fixes. Field names are scoped per case_id
    # (label_<case_id>_<modality>) since the primary and any linked
    # case can each have their own "website" modality needing its own,
    # independent dropdown.
    linked_case_summaries = fb.get_linked_cases(case_id)
    reviewable_cases = [case] + [fb.get_case(s["case_id"]) for s in linked_case_summaries]
    for reviewable in reviewable_cases:
        reviewable["modalities"] = reviewable["haeg_json"]["available_modalities"]
        reviewable["input_descriptions"] = _input_descriptions(reviewable)

    if request.method == "POST":
        reviewer_name = request.form.get("reviewer_name", "").strip() or "web-reviewer"
        submitted_any = False
        for reviewable in reviewable_cases:
            for modality in LABEL_OPTIONS:
                label = request.form.get(f"label_{reviewable['case_id']}_{modality}", "").strip()
                if not label:
                    continue
                feedback = fb.submit_feedback(
                    reviewable["case_id"], modality, submitted_label=label, submitted_by=reviewer_name
                )
                fb.verify_feedback(feedback["feedback_id"], verified_label=label, verified_by=reviewer_name)
                submitted_any = True
        if submitted_any:
            return redirect(url_for("review_list_page"))

    return render_template(
        "review_detail.html",
        case=case,
        linked_cases=reviewable_cases[1:],
        label_options=LABEL_OPTIONS,
        modality_display_names=MODALITY_DISPLAY_NAMES,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
