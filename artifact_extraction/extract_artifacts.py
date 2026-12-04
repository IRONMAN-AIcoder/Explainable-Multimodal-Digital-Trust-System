"""
artifact_extraction/extract_artifacts.py

Phase 8's second stage: takes the validated input from
adaptive_input_manager.input_manager.process_input() and prepares each
modality's artifact into the EXACT shape its prediction module's own
predict() already expects — confirmed directly from each module's real
signature, not assumed:

    website:  predict(url: str)               -> url passes through unchanged
    email:    predict(subject, body)          -> needs subject+body; NEW parsing
                                                  step for a raw .eml file, since
                                                  nothing in this project parsed
                                                  .eml before
    document: predict(file_path: str)         -> path passes through unchanged —
                                                  extraction already happens
                                                  INSIDE this call
    voice:    predict(audio_path: str)        -> path passes through unchanged

Beyond that, this module also DISCOVERS modalities embedded inside
what was given, not only the ones a caller explicitly supplied as
separate inputs — real evidence very often carries more than one kind
at once (a phishing link mentioned in an email's text or a document's
own content, a malicious attachment, or several of these together),
and HAEG's own cross-modal reasoning (supports/contradicts/
correlated_with) exists specifically to combine exactly this kind of
related evidence. Requiring a caller to already know a link or
attachment exists and separately re-supply it as its own input would
throw away most of the value of that cross-modal design. Concretely:
    - any URL mentioned in email body text (whether given directly as
      email_body or extracted from a .eml file) becomes a "website"
      artifact too
    - any URL mentioned in a document's extracted text — including
      inside an embedded macro's own source code — becomes a
      "website" artifact too
    - any document or audio attachment on a .eml file becomes a
      "document" or "voice" artifact too
    - any audio file embedded inside a .docx/.xlsx (both are ZIP
      archives) becomes a "voice" artifact too
Explicit input always wins over anything auto-discovered — if the
caller ALSO gave document_path or url directly, that is never
overwritten by something found embedded inside an email or document.
Every discovery rule here is a direct, confirmed extension of a real
extraction capability this project's own modules already have
(document text extraction already folds macro source into the same
text blob; email parsing already separates subject/body) — this
module does not invent new extraction capabilities from scratch, only
reuses what's already there more completely.

Every discovery that pulls a file out of something else (an email
attachment, an embedded office-document file) writes it to a NEW temp
file — extract_artifacts() tracks every one of these under the
"_temp_files" key in its own return value, and cleanup_temp_artifacts()
deletes them once a caller is done with predictions. Nothing here
deletes them automatically: the caller still needs each file to exist
long enough to actually call predict() on it.
"""

import os
import re
import zipfile
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from typing import Any, Dict, List, Optional

from EMDTS.common.filename_utils import named_temp_path

_URL_PATTERN = re.compile(r"https?://[^\s<>\"')]+")

# configs/voice_config.py is the single source of truth for this list —
# adaptive_input_manager/input_manager.py and webapp/app.py import the
# same tuple, so an embedded audio attachment found here is recognized
# consistently with a direct upload.
from EMDTS.configs.voice_config import SUPPORTED_AUDIO_EXTENSIONS as _AUDIO_EXTENSIONS


def _get_email_body_text(msg: EmailMessage) -> str:
    """
    Prefers the plain-text part for a multipart email — matching what
    the Email Module was actually trained on (plain text, not HTML
    markup) — falling back to the HTML part's raw content only if no
    plain-text part exists. Some text is better than none for this
    module's purposes: its own preprocessing already strips HTML tags
    regardless (see email/preprocessing/text_cleaning.py), so handing
    it raw HTML in the no-plain-text case degrades gracefully rather
    than failing outright.
    """
    if msg.is_multipart():
        plain_part = msg.get_body(preferencelist=("plain",))
        if plain_part is not None:
            return plain_part.get_content()
        html_part = msg.get_body(preferencelist=("html",))
        if html_part is not None:
            return html_part.get_content()
        return ""
    return msg.get_content()


def _find_all_urls(text: str) -> List[str]:
    """
    Every distinct http(s):// URL mentioned in text, in the order
    they appear — so EVERY link embedded in an email's or document's
    own content can be analyzed, not just the first one found. This
    used to stop at the first match (multiple links, tracking pixels,
    unsubscribe links etc. are common in real email) — extended on
    request to find them all, since a real phishing email or document
    can legitimately reference more than one link worth checking.
    Deduplicated (the same URL repeated twice only needs analyzing
    once) while preserving first-seen order, since order is what
    decides which one becomes THIS case's primary "website" artifact
    versus which become linked sub-cases (see extract_artifacts()).
    """
    if not text:
        return []
    seen = set()
    urls = []
    for match in _URL_PATTERN.finditer(text):
        # Strip common trailing punctuation a URL regex will often
        # over-capture (a link at the end of a sentence, a period).
        url = match.group(0).rstrip(".,;:!?)")
        if url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def _find_first_url(text: str) -> Optional[str]:
    """The first URL found, or None — a thin convenience over
    _find_all_urls() for callers that only need the primary one."""
    urls = _find_all_urls(text)
    return urls[0] if urls else None


def _save_attachment_to_temp(part, temp_paths: List[str]) -> str:
    filename = part.get_filename() or "attachment"
    # Keep the attachment's real file name (so e.g. "Invoice_March.docx"
    # is what a person later sees, not "tmpab12cd.docx") — see
    # common/filename_utils.py.
    path = named_temp_path(filename, fallback="attachment" + os.path.splitext(filename)[1])
    content = part.get_content()
    mode = "wb" if isinstance(content, bytes) else "w"
    with open(path, mode) as f:
        f.write(content)
    temp_paths.append(path)
    return path


def _find_attachments(msg: EmailMessage, document_extensions: tuple, temp_paths: List[str]) -> Dict[str, List[str]]:
    """
    Scans a parsed .eml message for EVERY attachment matching a
    supported document type and EVERY one matching a supported audio
    type (independently — an email can have both at once, e.g. a
    forwarded voice message alongside a malicious document, and can
    have several of either), saving each to its own temp file
    (appended to temp_paths for later cleanup — see
    cleanup_temp_artifacts() at the bottom of this file). Extended
    from "first of each kind only" on request: a real phishing email
    can legitimately carry more than one attachment worth checking.
    """
    found: Dict[str, List[str]] = {"document": [], "voice": []}
    for part in msg.iter_attachments():
        filename = part.get_filename()
        if not filename:
            continue
        ext = os.path.splitext(filename)[1].lower()
        if ext in document_extensions:
            found["document"].append(_save_attachment_to_temp(part, temp_paths))
        elif ext in _AUDIO_EXTENSIONS:
            found["voice"].append(_save_attachment_to_temp(part, temp_paths))
    return found


def _document_extensions() -> tuple:
    from EMDTS.configs.document_config import FORMAT_EXTENSIONS
    return tuple(ext for exts in FORMAT_EXTENSIONS.values() for ext in exts)


def _find_urls_in_document(file_path: str) -> List[str]:
    """
    Scans a document's extracted text — visible content AND embedded
    macro source combined, exactly what document_bilstm_inference.py's
    own predict() would see internally — for every URL, using the same
    _find_all_urls() as email's discovery above. A phishing link
    mentioned inside a malicious document, or even hidden inside a VBA
    macro's own source (e.g. a Shell() call downloading a payload from
    a URL), can be analyzed by the Website module alongside the
    document itself.

    Calls the SAME extraction functions the Document predictor already
    uses internally (detect_format, extract_document_text) rather than
    reimplementing extraction here — this does mean the document gets
    extracted twice in total when a URL is found (once here for
    scanning, once again inside predict() itself), a small, deliberate
    inefficiency preferred over touching or duplicating the Document
    module's own already-working extraction code.
    """
    from EMDTS.document.inference.document_bilstm_inference import detect_format
    from EMDTS.document.preprocessing.extractors import extract_document_text

    try:
        doc_format = detect_format(file_path)
    except ValueError:
        return []  # unrecognized extension — process_input()'s own validation already catches this; nothing to scan
    text = extract_document_text(file_path, doc_format)
    return _find_all_urls(text)


def _find_embedded_file_in_office_document(file_path: str, document_extensions: tuple, temp_paths: List[str]) -> Dict[str, str]:
    """
    .docx/.xlsx files are ZIP archives — Word/Excel's "Insert Object ->
    Create from File" feature embeds the ENTIRE source file inside
    word/embeddings/ or xl/embeddings/, keeping its real extension in
    many cases (not always — some embedding paths wrap it as an opaque
    OLE Compound File .bin blob instead, which this deliberately does
    NOT attempt to parse; that would need oletools-level OLE stream
    parsing, a materially bigger undertaking than reusing zipfile,
    which is already in the standard library). A malicious embedded
    file, triggered when a victim double-clicks an icon inside the
    document, is a real, documented attack pattern (embedded OLE
    package attacks) — not a speculative one.

    Only .docx/.xlsx are handled (both are ZIP-based); .doc/.xls
    (legacy OLE binary formats) and .pdf are NOT ZIP archives and are
    out of scope here for the same "don't parse OLE/PDF internals"
    reason as the .bin case above.

    Finds EVERY embedded file matching a supported document extension
    and EVERY one matching a supported audio extension, independently
    — extended from "first of each kind only" on request: a document
    can legitimately have more than one embedded object worth checking.
    """
    found: Dict[str, List[str]] = {"document": [], "voice": []}
    if os.path.splitext(file_path)[1].lower() not in (".docx", ".xlsx"):
        return found

    try:
        with zipfile.ZipFile(file_path) as z:
            embedded_names = [
                n for n in z.namelist()
                if "/embeddings/" in n.lower() and not n.endswith("/")
            ]
            for name in embedded_names:
                ext = os.path.splitext(name)[1].lower()
                if ext in document_extensions:
                    found["document"].append(_extract_zip_entry_to_temp(z, name, temp_paths))
                elif ext in _AUDIO_EXTENSIONS:
                    found["voice"].append(_extract_zip_entry_to_temp(z, name, temp_paths))
    except zipfile.BadZipFile:
        pass  # not actually a valid zip/docx/xlsx — nothing to scan, not an error worth raising here
    return found


def _extract_zip_entry_to_temp(z: zipfile.ZipFile, name: str, temp_paths: List[str]) -> str:
    ext = os.path.splitext(name)[1]
    # A zip entry's name is a path inside the archive (e.g.
    # "word/media/audio1.mp3") — named_temp_path keeps only its file-name
    # part, so an embedded file shows as "audio1.mp3" rather than a
    # random temp name.
    path = named_temp_path(name, fallback="embedded" + ext)
    with open(path, "wb") as out, z.open(name) as entry:
        out.write(entry.read())
    temp_paths.append(path)
    return path


def extract_artifacts(validated_input: Dict[str, Any]) -> Dict[str, Any]:
    """
    Public entry point — full documentation of the arguments and the
    returned dict is on _extract_artifacts_impl below, which does the work.

    This wrapper exists for one reason: _extract_artifacts_impl saves
    attachments, files embedded in a .docx/.xlsx, and pasted HTML to
    temporary files as it goes, and if it raises partway through (a
    corrupt attachment, an unexpected parser error) none of those temp
    files would ever be cleaned up — the caller (main.analyze()) only
    cleans up the dict this function returns, which doesn't exist if it
    raised. So on any failure the temp files made so far are removed here,
    then the original error is re-raised unchanged.
    """
    temp_paths: List[str] = []
    try:
        return _extract_artifacts_impl(validated_input, temp_paths)
    except BaseException:
        cleanup_temp_artifacts({"_temp_files": temp_paths})
        raise


def _extract_artifacts_impl(validated_input: Dict[str, Any], temp_paths: List[str]) -> Dict[str, Any]:
    """
    Args:
        validated_input: the dict returned by
            adaptive_input_manager.input_manager.process_input().

    Returns:
        {
            "website": {"url": ...},
            "email": {"subject": ..., "body": ...},
            "document": {"file_path": ...},
            "voice": {"audio_path": ...},
            "available_modalities": [...],   # sorted, computed from the keys
                                               # ABOVE — may include modalities
                                               # discovered inside an email or
                                               # document that were never
                                               # separately given as their own
                                               # input; this is the
                                               # authoritative list of what's
                                               # actually being analyzed, not
                                               # process_input()'s own
                                               # available_modalities (which
                                               # only reflects what was
                                               # explicitly supplied, before
                                               # any discovery happened)
            "embedded_urls": [{"value": ..., "context": "email"|"document"}, ...],
            "embedded_documents": [{"value": ..., "context": "email"|None}, ...],
            "embedded_voice": [{"value": ..., "context": "email"|"document"}, ...],
                                               # any ADDITIONAL candidates beyond
                                               # each one's primary artifact — an
                                               # email attachment beyond the
                                               # first, another URL mentioned in
                                               # an email/document's own text, a
                                               # document nested inside another
                                               # document, etc. "context" is
                                               # which artifact this one was
                                               # actually found inside, so it can
                                               # be analyzed ALONGSIDE that
                                               # artifact when processed (see
                                               # process_embedded_documents.py) —
                                               # the same way the primary one
                                               # already is, rather than in
                                               # isolation. context is None only
                                               # when there's genuinely nothing
                                               # to pair with (a document nested
                                               # in another document — HAEG has
                                               # one document slot, not two).
                                               # All three keys are only present
                                               # when something extra was
                                               # actually found; none are one of
                                               # the four modality keys, and none
                                               # are included in
                                               # available_modalities.
            "_temp_files": [...],             # every temp file THIS call
                                               # created (attachments, embedded
                                               # files) — pass this whole
                                               # result straight to
                                               # cleanup_temp_artifacts() once
                                               # you're done calling predict()
                                               # on everything; a file's
                                               # PRESENCE here, not its
                                               # location, is what marks it as
                                               # this module's own temp file
                                               # rather than a path you gave it
                                               # yourself — never assume
                                               # based on where a path sits.
        }
        Only keys for modalities actually present appear at all. Each
        modality's value is ready to hand straight to its own
        predictor's predict() call via keyword unpacking, e.g.
        URLMLPPredictor().predict(**artifacts["website"]),
        EmailBiLSTMPredictor().predict(**artifacts["email"]),
        DocumentBiLSTMPredictor().predict(**artifacts["document"]),
        VoiceConv1DPredictor().predict(**artifacts["voice"])
        — the dict keys here are deliberately named to match each
        predictor's real parameter names exactly, confirmed by reading
        each one directly, not assumed.
    """
    artifacts: Dict[str, Any] = {}
    # Every candidate for website/document/voice BEYOND the one that
    # becomes this case's primary artifact — surfaced at the end as
    # embedded_urls/embedded_documents/embedded_voice. Extended from
    # "first of each kind only" on request: real evidence can carry
    # more than one link or attachment worth checking, and each extra
    # one gets its own independent, linked case (see
    # artifact_extraction/process_embedded_documents.py) rather than
    # being silently dropped.
    #
    # Each entry also carries WHICH artifact it was actually found
    # inside ("email" or "document") — a URL found in an email's body
    # is exactly as much "part of that email" as the URL that happened
    # to end up primary; there's no principled reason only the first
    # one gets analyzed alongside its source while the rest are
    # evaluated in total isolation. That context lets each extra item
    # be paired with the real email/document output it came from when
    # it's processed (see process_embedded_documents.py), the same way
    # the primary artifact already is — instead of an arbitrary
    # asymmetry based purely on which one happened to appear first.
    # context is None only when there's genuinely nothing to pair with
    # — a document nested inside another document can't be "fused"
    # with it, since HAEG has exactly one document slot, not two.
    extra_urls: List[Dict[str, Optional[str]]] = []
    extra_documents: List[Dict[str, Optional[str]]] = []
    extra_voice: List[Dict[str, Optional[str]]] = []

    # Email is handled FIRST, and everything it discovers (embedded
    # URLs, attachments) is filled in here too — then explicit input
    # given directly for website/document/voice is applied LAST,
    # unconditionally, below. That ordering alone is what guarantees
    # explicit input always wins over something auto-discovered inside
    # an email, for all three, the same way, rather than mixing a
    # guard-check for one and reordering for the others. Whatever an
    # explicit value displaces isn't lost — it's added to the matching
    # extras list instead (keeping its real discovery context — an
    # email attachment displaced by an explicit document is still an
    # email attachment), since it's still a legitimate lead worth
    # analyzing on its own.
    if "email" in validated_input:
        email_input = validated_input["email"]
        if "eml_path" in email_input:
            with open(email_input["eml_path"], "rb") as f:
                msg = BytesParser(policy=policy.default).parse(f)
            subject = msg.get("subject", "") or ""
            body = _get_email_body_text(msg)
            artifacts["email"] = {"subject": subject, "body": body}

            discovered_urls = _find_all_urls(body)
            if discovered_urls:
                artifacts["website"] = {"url": discovered_urls[0]}
                extra_urls.extend({"value": u, "context": "email"} for u in discovered_urls[1:])

            attachments = _find_attachments(msg, _document_extensions(), temp_paths)
            if attachments["document"]:
                artifacts["document"] = {"file_path": attachments["document"][0]}
                extra_documents.extend({"value": p, "context": "email"} for p in attachments["document"][1:])
            if attachments["voice"]:
                artifacts["voice"] = {"audio_path": attachments["voice"][0]}
                extra_voice.extend({"value": p, "context": "email"} for p in attachments["voice"][1:])
        else:
            body = email_input["body"]
            artifacts["email"] = {"subject": email_input["subject"], "body": body}

            discovered_urls = _find_all_urls(body)
            if discovered_urls:
                artifacts["website"] = {"url": discovered_urls[0]}
                extra_urls.extend({"value": u, "context": "email"} for u in discovered_urls[1:])

    if "website" in validated_input:
        if "website" in artifacts:
            extra_urls.append({"value": artifacts["website"]["url"], "context": "email"})
        artifacts["website"] = {"url": validated_input["website"]["url"]}

    if "document" in validated_input:
        document_input = validated_input["document"]
        if "document" in artifacts:
            extra_documents.append({"value": artifacts["document"]["file_path"], "context": "email"})
        if "html_content" in document_input:
            # Pasted HTML is written to a real temp .html file and treated
            # exactly like an uploaded one from here on -- tracked in
            # temp_paths the same as an email attachment, so it gets cleaned
            # up the same way. This works cleanly ONLY because a .html
            # file's content IS its own plain-text representation; there's
            # no conversion happening, unlike PDF/Word/Excel.
            # Pasted text has no real file name, so give it a readable one
            # instead of a random temp name ("pasted_html.html" is what a
            # results page / explanation will show for it).
            html_temp_path = named_temp_path("pasted_html.html", fallback="pasted_html.html")
            with open(html_temp_path, "w", encoding="utf-8") as f:
                f.write(document_input["html_content"])
            temp_paths.append(html_temp_path)
            artifacts["document"] = {"file_path": html_temp_path}
        else:
            artifacts["document"] = {"file_path": document_input["path"]}

    if "voice" in validated_input:
        if "voice" in artifacts:
            extra_voice.append({"value": artifacts["voice"]["audio_path"], "context": "email"})
        artifacts["voice"] = {"audio_path": validated_input["voice"]["path"]}

    # Document text is also scanned for embedded URLs, same reasoning
    # as email's discovery above — deliberately placed AFTER explicit
    # website input is applied, so an explicitly-given URL (or one
    # already discovered from an email, processed earlier) is never
    # overridden by one found inside a document; if the "website" slot
    # is already taken, every URL found here becomes an extra rather
    # than just the ones beyond the first. Every one of these carries
    # "document" as its context, since that's genuinely where it was
    # found, regardless of whether it became primary or an extra.
    if "document" in artifacts:
        document_urls = _find_urls_in_document(artifacts["document"]["file_path"])
        if document_urls:
            if "website" not in artifacts:
                artifacts["website"] = {"url": document_urls[0]}
                extra_urls.extend({"value": u, "context": "document"} for u in document_urls[1:])
            else:
                extra_urls.extend({"value": u, "context": "document"} for u in document_urls)

    # Embedded files inside a .docx/.xlsx: an audio one routes straight
    # to "voice" if that slot is still empty (genuinely useful, no
    # conflict) — any beyond the first, or all of them if "voice" is
    # already taken, become extras, carrying "document" as their
    # context since that's the file they were embedded inside. A
    # document one is ALWAYS an extra, never a replacement, and its
    # context is None rather than "document": this project's whole
    # architecture supports exactly one artifact per modality per case
    # (confirmed throughout HAEG, every predict() call, everywhere),
    # and "document" is always already occupied by the very file being
    # scanned — there's no second document slot to pair it with in the
    # same HAEG call, unlike a URL or audio file, which pair with the
    # existing document/website/voice slots just fine. Each extra
    # becomes its own independent, linked case instead (see
    # artifact_extraction/process_embedded_documents.py).
    if "document" in artifacts:
        embedded = _find_embedded_file_in_office_document(artifacts["document"]["file_path"], _document_extensions(), temp_paths)
        if embedded["voice"]:
            if "voice" not in artifacts:
                artifacts["voice"] = {"audio_path": embedded["voice"][0]}
                extra_voice.extend({"value": p, "context": "document"} for p in embedded["voice"][1:])
            else:
                extra_voice.extend({"value": p, "context": "document"} for p in embedded["voice"])
        extra_documents.extend({"value": p, "context": None} for p in embedded["document"])

    # Deduplicated against each other AND against whatever became the
    # primary artifact — the same URL can genuinely appear in both an
    # email's body and its attached document, and re-analyzing it as
    # its own "extra" case would just be a redundant duplicate of the
    # primary one. Dedup is by value only (first occurrence's context
    # wins) — the same URL showing up as both "email" and "document"
    # context is vanishingly unlikely to matter differently either way.
    def _dedup(entries, exclude_value=None):
        seen = set()
        result = []
        for entry in entries:
            if entry["value"] == exclude_value or entry["value"] in seen:
                continue
            seen.add(entry["value"])
            result.append(entry)
        return result

    primary_url = artifacts.get("website", {}).get("url")
    extra_urls = _dedup(extra_urls, exclude_value=primary_url)
    extra_documents = _dedup(extra_documents)
    extra_voice = _dedup(extra_voice)

    if extra_urls:
        artifacts["embedded_urls"] = extra_urls
    if extra_documents:
        artifacts["embedded_documents"] = extra_documents
    if extra_voice:
        artifacts["embedded_voice"] = extra_voice

    artifacts["available_modalities"] = sorted(
        k for k in artifacts.keys()
        if k not in ("available_modalities", "_temp_files", "embedded_documents", "embedded_urls", "embedded_voice")
    )
    artifacts["_temp_files"] = temp_paths
    return artifacts


def cleanup_temp_artifacts(artifacts: Dict[str, Any]) -> None:
    """
    Deletes every temp file extract_artifacts() created for this call
    (email attachments, files embedded inside a .docx/.xlsx) — call
    this once you're done running predict() on everything in
    "artifacts", not before. Silently skips anything already gone
    (never an error to call this twice, or on a result where nothing
    was ever created) — matching this project's established pattern
    for idempotent cleanup (e.g. feedback/reset_feedback_repository.py
    reporting "already clean" rather than failing on a second run).
    Never touches document_path/audio_path/url values that were the
    caller's OWN input rather than something this module extracted —
    those were never added to "_temp_files" in the first place.
    """
    for path in artifacts.get("_temp_files", []):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        # Files made by named_temp_path() each live in their own throwaway
        # folder (that's how they keep their real name without colliding) —
        # remove that folder too, but ONLY if it's one of ours (by its
        # prefix) and now empty, never a caller's own directory.
        parent = os.path.dirname(path)
        if os.path.basename(parent).startswith("emdts_artifact_"):
            try:
                os.rmdir(parent)
            except OSError:
                pass
