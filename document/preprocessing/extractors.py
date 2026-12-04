"""
extractors.py

Extracts text content from each supported document format — Word,
Excel, HTML, PDF. Per the project's explicit design decision, "text"
here includes not just human-readable visible content but also:
    - VBA macro source code (Word/Excel) — extracted via oletools,
      which handles both legacy OLE (.doc/.xls) and modern OOXML
      (.docx/.docm/.xlsx/.xlsm) container formats.
    - PDF structural/action keywords (e.g. /JavaScript, /OpenAction,
      /Launch) — scanned directly from the raw file bytes, since these
      are the actual malicious-PDF indicators and don't appear in
      normal extracted page text.
    - HTML <script> tag contents — included naturally, since
      BeautifulSoup's get_text() includes all text nodes (including
      inside <script>/<style>) unless those tags are explicitly removed
      first, which this module deliberately does NOT do.

Every extractor is defensive: a single malformed/corrupted/unsupported
file must never crash the whole batch — each returns an empty string
(and the caller logs why) rather than raising, except for genuinely
unrecoverable errors (file not found).
"""

import os
import re
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.document_config import (  # noqa: E402
    MAX_EXTRACTED_CHARS_PER_FILE,
    PDF_SUSPICIOUS_KEYWORDS,
)


def _truncate(text: str) -> str:
    return text[:MAX_EXTRACTED_CHARS_PER_FILE] if text else text


# Minimum length for a printable-character run to be considered a
# meaningful "string" (below this, matches are mostly noise —
# incidental short byte sequences that happen to be printable).
_MIN_STRING_LENGTH = 4
# Below this many characters of format-specific extraction, the raw
# fallback kicks in — deliberately very low, since this should only
# catch genuine extraction FAILURE (no macros AND no readable visible
# text at all), not legitimately short-but-valid documents. A higher
# threshold was tested and found to trigger on normal short files too,
# polluting them with meaningless internal container metadata (e.g.
# .xlsx's internal "docProps/app.xml" filenames leaking through as
# "content") — this is deliberately conservative to avoid that.
_RAW_FALLBACK_THRESHOLD_CHARS = 10

_PRINTABLE_STRING_PATTERN = re.compile(
    rb"[\x20-\x7e]{" + str(_MIN_STRING_LENGTH).encode() + rb",}"
)


def extract_raw_strings_fallback(file_path: str, max_strings: int = 2000) -> str:
    """
    Classic malware-analysis "strings" extraction: scan the raw file
    bytes for runs of printable ASCII characters, regardless of whether
    the file's declared container format is valid, malformed, or
    unreadable by any format-specific parser. Used as a FALLBACK only
    (see extract_document_text) — catches files where structured
    extraction found little or nothing, which can happen with malformed
    or exploit-based malicious files that carry no macros and no
    conventionally-readable text (confirmed to occur in practice: some
    malicious "Excel" files in this project's dataset turned out to be
    legacy OLE-format files mislabeled with a .xlsx extension, with
    neither macros nor extractable visible text).

    Returns:
        Space-joined printable strings found, or "" if the file can't
        be read at all.
    """
    try:
        with open(file_path, "rb") as f:
            raw_bytes = f.read()
    except Exception:
        return ""

    matches = _PRINTABLE_STRING_PATTERN.findall(raw_bytes)[:max_strings]
    strings = [m.decode("ascii", errors="replace") for m in matches]
    return " ".join(strings)


def extract_macros(file_path: str) -> str:
    """
    Extract VBA macro source code from a Word/Excel file (works for both
    legacy OLE .doc/.xls and modern OOXML .docx/.docm/.xlsx/.xlsm — the
    format is auto-detected by oletools).

    Returns:
        Concatenated macro source code, or "" if the file has no macros,
        isn't a supported container format, or extraction fails for any
        reason (corrupted file, password-protected, etc.) — never raises.
    """
    try:
        from oletools.olevba import VBA_Parser

        vba_parser = VBA_Parser(file_path)
        if not vba_parser.detect_vba_macros():
            vba_parser.close()
            return ""

        macro_chunks = []
        for (_, _, vba_filename, vba_code) in vba_parser.extract_macros():
            if vba_code:
                macro_chunks.append(f"' MACRO: {vba_filename}\n{vba_code}")
        vba_parser.close()
        return "\n".join(macro_chunks)
    except Exception:
        return ""


def extract_word_text(file_path: str) -> str:
    """
    Extract visible paragraph text from a .docx/.docm file (python-docx
    only supports the modern OOXML zip-based format, not legacy .doc —
    for .doc files this returns "" and relies on extract_macros() to
    still capture the macro content, which is the primary signal for
    malicious Word documents anyway).
    """
    if not file_path.lower().endswith((".docx", ".docm")):
        return ""
    try:
        import docx

        doc = docx.Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text]
        return "\n".join(paragraphs)
    except Exception:
        return ""


def extract_excel_text(file_path: str) -> str:
    """
    Extract all cell values from every sheet of a .xlsx/.xlsm file
    (openpyxl only supports OOXML, not legacy .xls — same reasoning as
    Word: legacy files rely on extract_macros() for signal).
    """
    if not file_path.lower().endswith((".xlsx", ".xlsm")):
        return ""
    try:
        import openpyxl

        wb = openpyxl.load_workbook(file_path, data_only=False, read_only=True)
        cell_values = []
        for sheet in wb.worksheets:
            for row in sheet.iter_rows():
                for cell in row:
                    if cell.value is not None:
                        cell_values.append(str(cell.value))
        wb.close()
        return " ".join(cell_values)
    except Exception:
        return ""


def extract_html_text(file_path: str) -> str:
    """
    Extract all text content from an HTML file, DELIBERATELY including
    <script>/<style> tag contents — this is where malicious HTML's
    actual payload usually lives.

    Note: BeautifulSoup's get_text() silently EXCLUDES script/style tag
    contents by default (even though they're present in the parse tree
    as NavigableStrings) — confirmed via direct testing, not just
    documentation. So script/style text is extracted explicitly here
    and concatenated with the general get_text() output, rather than
    relying on get_text() alone to include it.
    """
    try:
        from bs4 import BeautifulSoup

        with open(file_path, "rb") as f:
            raw = f.read()
        soup = BeautifulSoup(raw, "html.parser")

        script_style_text = " ".join(
            tag.get_text() for tag in soup.find_all(["script", "style"])
        )
        general_text = soup.get_text(separator=" ")

        return general_text + " " + script_style_text
    except Exception:
        return ""


def extract_pdf_text(file_path: str) -> str:
    """
    Extract visible page text from a PDF, PLUS a scan of the raw file
    bytes for known suspicious structural/action keywords (see
    PDF_SUSPICIOUS_KEYWORDS) — these are the real malicious-PDF
    indicators (embedded JS, auto-open actions, embedded files, etc.)
    and don't show up in normal page text since they're PDF object
    dictionary keys, not document content.
    """
    text_parts = []

    try:
        import pdfplumber

        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
    except Exception:
        pass  # visible text extraction failing shouldn't block keyword scanning

    try:
        with open(file_path, "rb") as f:
            raw_bytes = f.read()
        raw_text = raw_bytes.decode("latin-1", errors="replace")
        keyword_hits = []
        for keyword in PDF_SUSPICIOUS_KEYWORDS:
            count = raw_text.count(keyword)
            if count > 0:
                keyword_hits.extend([keyword] * count)
        if keyword_hits:
            text_parts.append("PDF_KEYWORDS: " + " ".join(keyword_hits))
    except Exception:
        pass

    return "\n".join(text_parts)


def extract_document_text(file_path: str, doc_format: str) -> str:
    """
    Unified extraction entry point: combines visible/cell/page text with
    macro source code (for Word/Excel) or structural keywords (for PDF)
    into one text blob, per this module's extraction-depth decision.

    Args:
        file_path: Path to the document file.
        doc_format: One of "word", "excel", "html", "pdf" — determines
            which extractor(s) to use.

    Returns:
        Combined extracted text (truncated to MAX_EXTRACTED_CHARS_PER_FILE),
        or "" if extraction produced nothing usable (caller should treat
        this as a skippable file, not a crash).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Document not found: {file_path}")

    parts = []

    if doc_format == "word":
        parts.append(extract_word_text(file_path))
        parts.append(extract_macros(file_path))
    elif doc_format == "excel":
        parts.append(extract_excel_text(file_path))
        parts.append(extract_macros(file_path))
    elif doc_format == "html":
        parts.append(extract_html_text(file_path))
    elif doc_format == "pdf":
        parts.append(extract_pdf_text(file_path))
    else:
        raise ValueError(f"Unknown document format: {doc_format!r}")

    combined = "\n".join(p for p in parts if p)

    if len(combined) < _RAW_FALLBACK_THRESHOLD_CHARS:
        fallback_strings = extract_raw_strings_fallback(file_path)
        if fallback_strings:
            combined = (combined + "\nRAW_STRINGS: " + fallback_strings).strip()

    return _truncate(combined)


if __name__ == "__main__":
    # Smoke test with a tiny synthetic HTML file (doesn't require any
    # real dataset file).
    import tempfile

    html_content = "<html><body><p>Hello</p><script>alert('test')</script></body></html>"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
        f.write(html_content)
        temp_path = f.name

    result = extract_document_text(temp_path, "html")
    print(f"Extracted: {result!r}")
    os.remove(temp_path)
