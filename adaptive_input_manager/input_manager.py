"""
adaptive_input_manager/input_manager.py

Phase 8's first stage: the single entry point ahead of everything else
in the pipeline (User Input -> Adaptive Input Manager -> Artifact
Extraction -> Website/Email/Document/Voice Modules -> ... per this
project's own canonical architecture). Nothing before this component
existed — every script up to now has taken pre-validated, pre-
separated input directly (a URL already known to be a URL,
subject/body already split apart, a file path already known to exist)
because a person filled those fields in by hand. A real caller (a web
upload, an API request) can't make those same assumptions, so this is
where they get checked, for the first time anywhere in this project.

Deliberately does NOT touch any of the four prediction modules — none
of document/email/voice/website's own working code changes. This sits
strictly in front of them, validating and normalizing whatever's given
into the exact shape those modules already expect, and rejecting
anything malformed clearly and early, before it can fail confusingly
several layers deeper.
"""

import os
import sys
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# Insert the PARENT of EMDTS/ (not EMDTS/ itself) onto sys.path, and import
# everything as "EMDTS.<pkg>...". This is deliberate: EMDTS/email/ would
# otherwise shadow Python's standard library `email` module the moment
# EMDTS/ is on sys.path, breaking anything (ours or a dependency's) that
# does `import email` for the rest of the process. Same fix already used
# throughout this project (website/training/train_screenshot_model.py,
# document/inference/document_bilstm_inference.py, etc.).
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

# configs/voice_config.py is the single source of truth for this list
# — webapp/app.py and artifact_extraction/extract_artifacts.py import
# the same tuple, so a format accepted here is accepted everywhere an
# upload or an embedded attachment gets classified. This early check is
# just a clear, immediate validation error; voice/preprocessing/
# audio_feature_extractor.py's load_audio() is what actually determines
# whether a given file decodes (librosa/soundfile first, ffmpeg as a
# fallback for anything that backend doesn't recognize by content).
from EMDTS.configs.voice_config import SUPPORTED_AUDIO_EXTENSIONS as _SUPPORTED_AUDIO_EXTENSIONS


class InputValidationError(ValueError):
    """
    Raised when one or more provided inputs are malformed — carries
    EVERY problem found, not just the first one, so a caller (e.g. a
    web form validating several fields at once) can report everything
    wrong in one pass rather than making someone fix one field,
    resubmit, hit the next error, and repeat.
    """

    def __init__(self, problems: List[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


def _validate_url(url: str) -> Optional[str]:
    if not url or not url.strip():
        return "URL is empty."
    parsed = urlparse(url.strip())
    if not parsed.scheme or not parsed.netloc:
        return f"{url!r} doesn't look like a valid URL (missing scheme or host — e.g. 'https://example.com')."
    if parsed.scheme not in ("http", "https"):
        # A syntactically well-formed URL isn't necessarily an http(s)
        # one — confirmed as a real gap: "ftp://example.com/file" was
        # passing this check before. The Website module's whole
        # pipeline (DNS lookup, WHOIS, a browser-rendered screenshot)
        # is built around http(s) pages specifically; something like
        # ftp:// or file:///etc/passwd isn't a meaningful input for it,
        # and letting it through here would just fail confusingly
        # several layers deeper instead of with a clear message now.
        return f"{url!r} uses scheme {parsed.scheme!r}, but only http:// and https:// URLs can be analyzed."
    return None


def _validate_email(subject: Optional[str], body: Optional[str], eml_path: Optional[str]) -> Optional[str]:
    if eml_path:
        if subject or body:
            return "Provide EITHER an .eml file OR subject/body text for email, not both."
        if not os.path.exists(eml_path):
            return f"Email file not found: {eml_path}"
        if os.path.getsize(eml_path) == 0:
            return f"Email file is empty: {eml_path}"
        return None
    if not (subject or body):
        return "Email input given but both subject and body are empty."
    return None


def _validate_file(path: str, label: str, supported_extensions: Optional[tuple] = None) -> Optional[str]:
    if not path or not path.strip():
        return f"{label} path is empty."
    if not os.path.exists(path):
        return f"{label} file not found: {path}"
    if os.path.getsize(path) == 0:
        return f"{label} file is empty: {path}"
    if supported_extensions is not None:
        ext = os.path.splitext(path)[1].lower()
        if ext not in supported_extensions:
            return f"{label} file {path!r} has an unsupported extension {ext!r}. Supported: {supported_extensions}"
    return None


def process_input(
    url: Optional[str] = None,
    email_subject: Optional[str] = None,
    email_body: Optional[str] = None,
    email_eml_path: Optional[str] = None,
    document_path: Optional[str] = None,
    document_html_content: Optional[str] = None,
    audio_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validates whatever raw input is given and reports exactly which
    modalities are present and ready to move on to Artifact Extraction.

    Args:
        url: a URL to analyze (Website modality).
        email_subject, email_body: pre-separated email text (Email
            modality) — for a caller that already has these apart,
            e.g. a web form with separate subject/body fields.
        email_eml_path: OR a path to a raw .eml file instead (Email
            modality) — for a caller handing over an uploaded email
            file. Give this OR email_subject/email_body, not both.
        document_path: path to a document file (Document modality).
        document_html_content: OR raw HTML markup as text instead
            (Document modality, HTML format only) — for a caller with
            pasted HTML rather than an uploaded file. Give this OR
            document_path, not both. HTML specifically is safe to
            accept as pasted text because a .html file's content IS
            its own plain-text representation — there's no format
            conversion happening, unlike PDF/Word/Excel, which are
            binary/structured formats that can't be represented as
            pasted text without losing everything the real extractor
            (and the trained model) actually looks at. Deliberately
            NOT extended to those three for that reason — accepting
            plain text and silently treating it as if it were a real
            PDF/Word/Excel file would produce a prediction dressed up
            as more reliable than it actually is.
        audio_path: path to an audio file (Voice modality).

    Returns:
        {
            "available_modalities": [...],  # sorted list of modality names present
            "website": {"url": ...},        # only present if given
            "email": {"subject":..., "body":...} or {"eml_path":...},  # only present if given
            "document": {"path": ...} or {"html_content": ...},  # only present if given
            "voice": {"path": ...},         # only present if given
        }
        Only keys for modalities actually given appear at all — the
        same graceful-degradation convention HAEG itself already uses.

    Raises:
        InputValidationError: if nothing at all was given, or if
            anything given is malformed — carries every problem found,
            not just the first.
    """
    problems: List[str] = []
    result: Dict[str, Any] = {}

    if url is not None:
        problem = _validate_url(url)
        if problem:
            problems.append(f"Website: {problem}")
        else:
            result["website"] = {"url": url.strip()}

    if email_subject is not None or email_body is not None or email_eml_path is not None:
        problem = _validate_email(email_subject, email_body, email_eml_path)
        if problem:
            problems.append(f"Email: {problem}")
        elif email_eml_path:
            result["email"] = {"eml_path": email_eml_path}
        else:
            result["email"] = {"subject": email_subject, "body": email_body}

    if document_path is not None or document_html_content is not None:
        if document_path is not None and document_html_content is not None:
            problems.append("Document: provide EITHER document_path OR document_html_content, not both.")
        elif document_html_content is not None:
            if not document_html_content.strip():
                problems.append("Document: document_html_content is empty.")
            else:
                result["document"] = {"html_content": document_html_content}
        else:
            from EMDTS.configs.document_config import FORMAT_EXTENSIONS
            all_document_extensions = tuple(ext for exts in FORMAT_EXTENSIONS.values() for ext in exts)
            problem = _validate_file(document_path, "Document", all_document_extensions)
            if problem:
                problems.append(f"Document: {problem}")
            else:
                result["document"] = {"path": document_path}

    if audio_path is not None:
        problem = _validate_file(audio_path, "Audio", _SUPPORTED_AUDIO_EXTENSIONS)
        if problem:
            problems.append(f"Voice: {problem}")
        else:
            result["voice"] = {"path": audio_path}

    if not result and not problems:
        problems.append(
            "No input provided at all — give at least one of url, email_subject/email_body, "
            "email_eml_path, document_path, audio_path."
        )

    if problems:
        raise InputValidationError(problems)

    result["available_modalities"] = sorted(result.keys())
    return result
