"""
tokenizer_utils.py

Vocabulary construction and sequence padding for the Email Module,
implementing the spec's pipeline:

    ... -> Tokenization -> Vocabulary Construction -> Sequence Padding
    -> Embedding Layer -> BiLSTM

Uses Keras's Tokenizer (word-level, frequency-capped at VOCAB_SIZE) and
pad_sequences. The fitted tokenizer is saved after training and reloaded
at inference time so training and inference always share the exact same
word-to-index mapping.
"""

import os
import sys

import joblib
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.email_config import (  # noqa: E402
    MAX_SEQUENCE_LENGTH,
    OOV_TOKEN,
    VOCAB_SIZE,
)


def build_tokenizer(texts: list) -> Tokenizer:
    """
    Fit a new Keras Tokenizer on a list of cleaned text strings (training
    data only — never re-fit at inference time).

    Args:
        texts: List of already-cleaned email text strings (see
            text_cleaning.clean_email_text).

    Returns:
        A fitted Tokenizer, capped at VOCAB_SIZE most frequent words, with
        OOV_TOKEN used for any word outside that vocabulary.
    """
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token=OOV_TOKEN)
    tokenizer.fit_on_texts(texts)
    return tokenizer


def texts_to_padded_sequences(tokenizer: Tokenizer, texts: list) -> np.ndarray:
    """
    Convert a list of cleaned text strings into a padded integer-sequence
    matrix, using an ALREADY-FITTED tokenizer (from build_tokenizer at
    training time, or load_tokenizer at inference time) — the tokenizer is
    never re-fit here, ensuring identical vocabulary between training and
    inference.

    Args:
        tokenizer: A fitted Tokenizer.
        texts: List of cleaned text strings.

    Returns:
        A numpy array of shape (len(texts), MAX_SEQUENCE_LENGTH), padded
        with 0s at the end and truncated at the end for sequences longer
        than MAX_SEQUENCE_LENGTH.
    """
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(
        sequences, maxlen=MAX_SEQUENCE_LENGTH, padding="post", truncating="post"
    )


def split_text_into_chunks(cleaned_text: str, chunk_size: int = MAX_SEQUENCE_LENGTH) -> list:
    """
    Split cleaned email text into non-overlapping word-level chunks of up
    to chunk_size words each, so a long email's full content can be
    analyzed instead of only the first MAX_SEQUENCE_LENGTH tokens
    (whatever the trained model can't see, it can't flag).

    This mirrors the Voice Module's multi-window inference approach
    (splitting long audio into independent fixed-length windows and
    scoring each — see voice/preprocessing/audio_feature_extractor.py's
    split_into_windows): the trained model itself is NOT retrained or
    modified to accept variable-length input, since averaging evidence
    uniformly across an entire long input risks diluting a short
    malicious segment buried in otherwise-normal text (e.g. a phishing
    email that opens with several paragraphs of innocuous boilerplate
    before the malicious payload). Splitting into independent chunks and
    scoring each is more sensitive to exactly that "brief bad segment
    inside a long benign-looking whole" case than a single averaged
    prediction over everything would be.

    Chunking happens on whitespace-separated words as a close, simple
    proxy for the tokenizer's own token count (the text has already been
    lowercased/cleaned by this point) — exact token-count precision isn't
    required, just reasonably-sized chunks under the model's fixed input
    length.

    Args:
        cleaned_text: Output of text_cleaning.clean_email_text.
        chunk_size: Max words per chunk. Defaults to MAX_SEQUENCE_LENGTH.

    Returns:
        A list of chunk strings (each chunk's words rejoined with single
        spaces). A short email still returns exactly one chunk, matching
        the original single-chunk behavior — chunking only changes
        anything for emails that actually exceed chunk_size words.
    """
    words = cleaned_text.split()
    if not words:
        return [cleaned_text]  # empty/whitespace-only text — nothing to chunk

    chunks = []
    for start in range(0, len(words), chunk_size):
        chunk_words = words[start : start + chunk_size]
        chunks.append(" ".join(chunk_words))

    return chunks


def save_tokenizer(tokenizer: Tokenizer, path: str) -> None:
    """Persist a fitted tokenizer to disk for inference-time reuse."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(tokenizer, path)


def load_tokenizer(path: str) -> Tokenizer:
    """
    Load a previously-fitted tokenizer.

    Raises:
        FileNotFoundError: if no tokenizer has been saved at this path yet
            (i.e. training hasn't been run).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Tokenizer not found at {path}. Run "
            f"email/training/train_email_bilstm.py first."
        )
    return joblib.load(path)


if __name__ == "__main__":
    sample_texts = [
        "urgent verify your account now",
        "meeting notes attached for review",
        "urgent your account has been suspended verify now",
    ]
    tok = build_tokenizer(sample_texts)
    padded = texts_to_padded_sequences(tok, sample_texts)
    print("Vocabulary size (fitted):", len(tok.word_index))
    print("Padded sequence shape:", padded.shape)
    print(padded)
