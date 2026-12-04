"""
tokenizer_utils.py

Character-level vocabulary construction and sequence padding for the
Document Module — see configs/document_config.py for why character-level
(not word-level, unlike Email) was chosen: obfuscated macro/script
content doesn't tokenize meaningfully into "words".

Also provides split_text_into_chunks, the character-level equivalent of
Email's word-level chunking (email/preprocessing/tokenizer_utils.py) and
Voice's multi-window inference — used at inference time only, so a long
document's full content can be analyzed instead of just the first
MAX_SEQUENCE_LENGTH characters.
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

from EMDTS.configs.document_config import (  # noqa: E402
    CHAR_VOCAB_SIZE,
    MAX_SEQUENCE_LENGTH,
    OOV_TOKEN,
)


def build_tokenizer(texts: list) -> Tokenizer:
    """
    Fit a new character-level Keras Tokenizer on a list of cleaned text
    strings (training data only — never re-fit at inference time).

    Args:
        texts: List of already-cleaned document text strings (see
            text_cleaning.clean_document_text).

    Returns:
        A fitted Tokenizer with char_level=True, capped at
        CHAR_VOCAB_SIZE most frequent characters.
    """
    tokenizer = Tokenizer(num_words=CHAR_VOCAB_SIZE, oov_token=OOV_TOKEN, char_level=True)
    tokenizer.fit_on_texts(texts)
    return tokenizer


def texts_to_padded_sequences(tokenizer: Tokenizer, texts: list) -> np.ndarray:
    """
    Convert a list of cleaned text strings into a padded integer-sequence
    matrix (character-level), using an ALREADY-FITTED tokenizer.

    Returns:
        Array of shape (len(texts), MAX_SEQUENCE_LENGTH), padded with 0s
        and truncated at the end for sequences longer than
        MAX_SEQUENCE_LENGTH.
    """
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(
        sequences, maxlen=MAX_SEQUENCE_LENGTH, padding="post", truncating="post"
    )


def split_text_into_chunks(cleaned_text: str, chunk_size: int = MAX_SEQUENCE_LENGTH) -> list:
    """
    Split cleaned document text into non-overlapping character-level
    chunks of up to chunk_size characters each — the character-level
    equivalent of Email's word-level chunking, used at INFERENCE TIME
    ONLY (no retraining) so a long document's full content can be
    analyzed, not just its first MAX_SEQUENCE_LENGTH characters. See
    email/preprocessing/tokenizer_utils.py's split_text_into_chunks for
    the full design reasoning (mirrors Voice's multi-window approach).

    Args:
        cleaned_text: Output of text_cleaning.clean_document_text.
        chunk_size: Max characters per chunk. Defaults to
            MAX_SEQUENCE_LENGTH.

    Returns:
        A list of chunk strings. A short document still returns exactly
        one chunk — chunking only changes anything for documents that
        actually exceed chunk_size characters.
    """
    if not cleaned_text:
        return [cleaned_text]

    return [
        cleaned_text[start : start + chunk_size]
        for start in range(0, len(cleaned_text), chunk_size)
    ]


def save_tokenizer(tokenizer: Tokenizer, path: str) -> None:
    """Persist a fitted tokenizer to disk for inference-time reuse."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(tokenizer, path)


def load_tokenizer(path: str) -> Tokenizer:
    """
    Load a previously-fitted tokenizer.

    Raises:
        FileNotFoundError: if no tokenizer has been saved at this path
            yet (i.e. training hasn't been run).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Tokenizer not found at {path}. Run "
            f"document/training/train_document_bilstm.py first."
        )
    return joblib.load(path)


if __name__ == "__main__":
    sample_texts = [
        "sub autoopen() shell(\"cmd.exe\") end sub",
        "this is a normal document with regular prose.",
    ]
    tok = build_tokenizer(sample_texts)
    padded = texts_to_padded_sequences(tok, sample_texts)
    print("Character vocabulary size (fitted):", len(tok.word_index))
    print("Padded sequence shape:", padded.shape)

    long_text = "a" * 7500
    chunks = split_text_into_chunks(long_text, chunk_size=3000)
    print(f"Chunking 7500 chars into 3000-char chunks: {len(chunks)} chunks, "
          f"sizes: {[len(c) for c in chunks]}")
