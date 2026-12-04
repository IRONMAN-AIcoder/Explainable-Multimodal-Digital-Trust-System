"""
text_cleaning.py

Light cleaning for extracted document content (visible text + macro
source code + PDF keywords + HTML/script content — see extractors.py).

Deliberately much lighter-touch than Email's text_cleaning.py: Email
strips HTML tags and normalizes prose aggressively because the SIGNAL
there is natural-language meaning. Here, the signal is often exactly
the syntax Email would strip — parentheses, quotes, semicolons,
brackets in VBA/JS code, PDF keyword slashes. Cleaning here only
removes things that are genuinely noise for a character-level model
(null bytes, other non-printable control characters) and normalizes
excessive whitespace — nothing that would destroy code structure.
"""

import re

# Control characters except newline/tab, which carry some structural
# meaning in code and are kept.
_CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_EXCESSIVE_WHITESPACE_PATTERN = re.compile(r"[ \t]{3,}")
_EXCESSIVE_NEWLINES_PATTERN = re.compile(r"\n{4,}")


def clean_document_text(raw_text: str) -> str:
    """
    Light cleaning of extracted document text, preserving code syntax.

    Args:
        raw_text: Output of extractors.extract_document_text.

    Returns:
        Cleaned text: null/control characters removed, excessive
        whitespace/newlines collapsed, lowercased (for a smaller,
        denser character vocabulary — case itself isn't treated as a
        reliable standalone malicious signal here).
    """
    if not raw_text:
        return ""

    text = raw_text.lower()
    text = _CONTROL_CHAR_PATTERN.sub("", text)
    text = _EXCESSIVE_WHITESPACE_PATTERN.sub(" ", text)
    text = _EXCESSIVE_NEWLINES_PATTERN.sub("\n\n\n", text)

    return text.strip()


if __name__ == "__main__":
    sample = "Sub AutoOpen()\x00\x01\n\n\n\n\nShell(\"cmd.exe   /c calc.exe\")\nEnd Sub"
    print(repr(clean_document_text(sample)))
