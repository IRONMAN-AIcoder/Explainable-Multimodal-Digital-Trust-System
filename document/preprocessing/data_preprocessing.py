"""
data_preprocessing.py

Training-time preprocessing for the Document Module.

Responsibilities:
    - Scan BENIGN_DIRS/MALICIOUS_DIRS (per format) for document files.
    - Extract text (extractors.py — visible content + macros/keywords/
      scripts) for every file, with disk caching (extraction is the
      slow part — running olevba/pdfplumber/openpyxl across tens of
      thousands of files is not something to repeat on every run) and
      concurrent processing.
    - Clean extracted text (text_cleaning.py).
    - Split into train/validation/test (stratified by label).
    - Fit a character-level tokenizer on the training split only.
    - Persist the tokenizer, label encoder, and canonical class order so
      inference-time preprocessing uses identical transformation.

This module does NOT build or train the model — see
document/training/train_document_bilstm.py for that.
"""

import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.document_config import (  # noqa: E402
    BENIGN_DIRS,
    DOCUMENT_LABEL_ENCODER_PATH,
    DOCUMENT_TOKENIZER_PATH,
    EXTRACTED_TEXT_CACHE_DIR,
    EXTRACTION_MAX_WORKERS,
    FORMAT_EXTENSIONS,
    MALICIOUS_DIRS,
    RANDOM_STATE,
    TEST_SIZE,
    VAL_SIZE,
)
from EMDTS.document.preprocessing.extractors import extract_document_text  # noqa: E402
from EMDTS.document.preprocessing.text_cleaning import clean_document_text  # noqa: E402
from EMDTS.document.preprocessing.tokenizer_utils import (  # noqa: E402
    build_tokenizer,
    save_tokenizer,
    texts_to_padded_sequences,
)


def scan_directory(directory: str, formats_and_labels: list, max_per_category: int = 0) -> pd.DataFrame:
    """
    List every matching file for the given (format, label) pairs,
    searching RECURSIVELY under each configured directory — so nested
    subfolder structures (e.g. a benign-PDF set organized as
    Benign/Ben01/*.pdf, Benign/Ben02/*.pdf, ...) are found automatically
    without needing the dataset manually flattened first.

    Args:
        directory: unused here — kept for signature symmetry with other
            modules; actual directories come from formats_and_labels.
        formats_and_labels: list of (dir_path, doc_format, label) tuples.
        max_per_category: if > 0, cap the number of files taken from
            EACH (format, label) folder to this many (e.g. 2000 keeps
            dataset size — and extraction time — manageable while still
            giving every format/class combination representation).
            0 = no cap, use every file found.

    Returns:
        DataFrame with columns: path, format, label.
    """
    rows = []
    for dir_path, doc_format, label in formats_and_labels:
        if not os.path.isdir(dir_path):
            print(f"  NOTE: directory not found, skipping: {dir_path}")
            continue
        extensions = FORMAT_EXTENSIONS[doc_format]
        matching_paths = []
        for root, _, filenames in os.walk(dir_path):
            for fname in filenames:
                if fname.lower().endswith(extensions):
                    matching_paths.append(os.path.join(root, fname))

        if max_per_category and len(matching_paths) > max_per_category:
            # Fixed seed for reproducibility — same subset every run.
            rng = np.random.RandomState(RANDOM_STATE)
            idx = rng.choice(len(matching_paths), size=max_per_category, replace=False)
            matching_paths = [matching_paths[i] for i in idx]

        for full_path in matching_paths:
            rows.append({"path": full_path, "format": doc_format, "label": label})
        print(f"  {dir_path}: {len(matching_paths)} {doc_format} files ({label})")
    return pd.DataFrame(rows)


def build_file_manifest(max_per_category: int = 0) -> pd.DataFrame:
    """
    Build the full file manifest across all formats and both classes,
    using the directories configured in BENIGN_DIRS/MALICIOUS_DIRS.

    Args:
        max_per_category: see scan_directory — cap files per
            (format, label) folder. 0 = no cap.
    """
    formats_and_labels = []
    for fmt, dir_path in BENIGN_DIRS.items():
        formats_and_labels.append((dir_path, fmt, "Safe"))
    for fmt, dir_path in MALICIOUS_DIRS.items():
        formats_and_labels.append((dir_path, fmt, "Malicious"))

    print("Scanning dataset directories:")
    return scan_directory(None, formats_and_labels, max_per_category)


def _cache_path_for_file(file_path: str) -> str:
    digest = hashlib.sha1(file_path.encode("utf-8")).hexdigest()[:16]
    base = os.path.splitext(os.path.basename(file_path))[0]
    safe_base = "".join(c if c.isalnum() else "_" for c in base)[:40]
    return os.path.join(EXTRACTED_TEXT_CACHE_DIR, f"{safe_base}_{digest}.txt")


def _extract_one(row) -> dict:
    """Worker function: extract + clean text for one file, using the cache if present."""
    cache_path = _cache_path_for_file(row["path"])
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8", errors="replace") as f:
            cleaned = f.read()
        return {**row, "cleaned_text": cleaned, "_error": None}

    try:
        raw_text = extract_document_text(row["path"], row["format"])
        cleaned = clean_document_text(raw_text)
        os.makedirs(EXTRACTED_TEXT_CACHE_DIR, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8", errors="replace") as f:
            f.write(cleaned)
        return {**row, "cleaned_text": cleaned, "_error": None}
    except Exception as exc:  # noqa: BLE001 — one bad file must not kill the whole run
        return {**row, "cleaned_text": "", "_error": str(exc)}


def extract_all(manifest_df: pd.DataFrame, max_workers: int = EXTRACTION_MAX_WORKERS) -> pd.DataFrame:
    """
    Extract (or load cached) text for every file in the manifest,
    concurrently. Files that extract to empty text (corrupted,
    unsupported, extraction failure) are dropped with a printed count —
    they carry no signal and would just be noise/padding for the model.
    """
    results, errors, empty = [], [], 0
    start = time.time()
    n = len(manifest_df)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_extract_one, row): row for _, row in manifest_df.iterrows()}
        for i, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            if result.get("_error"):
                errors.append(result)
            elif not result["cleaned_text"].strip():
                empty += 1
            else:
                results.append(result)

            if i % 500 == 0 or i == n:
                elapsed = time.time() - start
                rate = i / elapsed if elapsed > 0 else 0
                remaining = (n - i) / rate if rate > 0 else float("inf")
                print(f"  Extracted {i}/{n} ({elapsed:.0f}s elapsed, "
                      f"~{remaining:.0f}s remaining)")

    print(f"\nExtraction done in {time.time()-start:.1f}s. "
          f"Usable: {len(results)} | Empty (dropped): {empty} | Errors: {len(errors)}")
    if errors:
        print("Sample of extraction errors:")
        for e in errors[:5]:
            print(f"  {e['path']}: {e['_error']}")

    if not results:
        raise RuntimeError("No files were successfully extracted with usable text.")

    return pd.DataFrame(results)[["path", "format", "label", "cleaned_text"]]


def split_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split into train/validation/test using stratified sampling on the
    label column, so class balance is preserved across splits.
    """
    train_val_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["label"], random_state=RANDOM_STATE
    )
    train_df, val_df = train_test_split(
        train_val_df, test_size=VAL_SIZE, stratify=train_val_df["label"],
        random_state=RANDOM_STATE,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def prepare_training_data(max_per_category: int = 0):
    """
    End-to-end preprocessing entry point used by the training script.

    Args:
        max_per_category: cap on files per (format, label) folder — see
            scan_directory. 0 = no cap, use the full dataset.

    Returns:
        dict with keys: X_train, y_train, X_val, y_val, X_test, y_test,
        tokenizer, encoder, train_df, val_df, test_df
    """
    manifest_df = build_file_manifest(max_per_category)
    print(f"\nTotal files found: {len(manifest_df)}")
    print(manifest_df.groupby(["format", "label"]).size())

    print(f"\nExtracting text (cached to {EXTRACTED_TEXT_CACHE_DIR} — "
          f"reruns will be fast)...")
    extracted_df = extract_all(manifest_df)

    # CRITICAL: extract_all() uses a ThreadPoolExecutor and collects
    # results via as_completed(), which returns them in COMPLETION
    # order, not submission order — non-deterministic across separate
    # runs even with identical input files. Sorting by path here makes
    # everything downstream (train_test_split's row assignment, and
    # therefore the tokenizer fit on train_df) fully deterministic and
    # reproducible across separate calls to this function, given the
    # same underlying files. Without this, a SEPARATE call to
    # prepare_training_data() (e.g. from evaluate_document_bilstm.py,
    # run in a different process/session than training) could silently
    # reconstruct a DIFFERENT train/test split AND fit a DIFFERENT
    # tokenizer than what the model was actually trained with — even
    # though total file counts would still match, masking the problem.
    # Confirmed as the root cause of a real evaluation-result mismatch:
    # a model with healthy ~95% validation accuracy during training
    # evaluated at ~69% accuracy when evaluate_document_bilstm.py was
    # run as a separate prepare_training_data() call afterward.
    extracted_df = extracted_df.sort_values("path").reset_index(drop=True)

    print(f"\nUsable dataset: {len(extracted_df)} files")
    print(extracted_df.groupby(["format", "label"]).size())

    train_df, val_df, test_df = split_dataset(extracted_df)
    print(f"\nTrain: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    tokenizer = build_tokenizer(train_df["cleaned_text"].tolist())
    save_tokenizer(tokenizer, DOCUMENT_TOKENIZER_PATH)
    print(f"Character vocabulary size: {len(tokenizer.word_index)}")

    X_train = texts_to_padded_sequences(tokenizer, train_df["cleaned_text"].tolist())
    X_val = texts_to_padded_sequences(tokenizer, val_df["cleaned_text"].tolist())
    X_test = texts_to_padded_sequences(tokenizer, test_df["cleaned_text"].tolist())

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train_df["label"].values)
    y_val = encoder.transform(val_df["label"].values)
    y_test = encoder.transform(test_df["label"].values)

    os.makedirs(os.path.dirname(DOCUMENT_LABEL_ENCODER_PATH), exist_ok=True)
    joblib.dump(encoder, DOCUMENT_LABEL_ENCODER_PATH)
    print(f"Label classes: {list(encoder.classes_)}")

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "tokenizer": tokenizer, "encoder": encoder,
        "train_df": train_df, "val_df": val_df, "test_df": test_df,
    }
