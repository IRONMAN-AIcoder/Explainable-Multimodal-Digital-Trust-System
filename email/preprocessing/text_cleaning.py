"""
text_cleaning.py

Text cleaning pipeline for the Email Module, implementing the exact
preprocessing sequence from the spec:

    Subject + Body -> Merge Text -> Lowercase -> Remove HTML (if present)
    -> Remove unnecessary whitespace -> (tokenization happens separately,
    see tokenizer_utils.py)

This must produce IDENTICAL output at training time and inference time —
every function here is a pure function of its input text, with no
dataset-specific assumptions, so the same code path is used everywhere.
"""

import html
import re

_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def merge_subject_and_body(subject: str, body: str) -> str:
    """
    Combine an email's subject and body into one text blob, per spec.
    Handles missing/None values gracefully (some emails may lack a
    subject or have an empty body) rather than crashing.
    """
    subject = subject or ""
    body = body or ""
    return f"{subject}\n{body}"


def remove_html(text: str) -> str:
    """
    Strip HTML tags and decode HTML entities (e.g. "&amp;" -> "&"),
    common in HTML-formatted emails.
    """
    text = html.unescape(text)
    text = _HTML_TAG_PATTERN.sub(" ", text)
    return text


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace (spaces, tabs, newlines) into a single space."""
    return _WHITESPACE_PATTERN.sub(" ", text).strip()


def clean_email_text(subject: str, body: str) -> str:
    """
    Full text-cleaning pipeline, exactly matching the spec's sequence:
    merge -> lowercase -> remove HTML -> remove unnecessary whitespace.

    This is the SINGLE function used by both training-time preprocessing
    (email/preprocessing/data_preprocessing.py) and inference-time
    preprocessing (email/inference/email_bilstm_inference.py) — guarantees
    identical preprocessing, per the project's requirements.

    Args:
        subject: Email subject line (may be empty/None).
        body: Email body text (may be empty/None).

    Returns:
        Cleaned, lowercased, whitespace-normalized text ready for
        tokenization.
    """
    text = merge_subject_and_body(subject, body)
    text = text.lower()
    text = remove_html(text)
    text = normalize_whitespace(text)
    return text


if __name__ == "__main__":
    sample_subject = "URGENT: Verify Your Account NOW!!"
    sample_body = "<p>Dear customer,</p><p>Click <a href='http://evil.example'>here</a>   to verify.</p>"
    print(clean_email_text(sample_subject, sample_body))
