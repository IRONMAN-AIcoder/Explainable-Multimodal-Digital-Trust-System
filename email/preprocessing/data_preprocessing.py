"""
data_preprocessing.py

Training-time preprocessing for the Email Module.

Loads and merges the 4 training datasets (CEAS_08, SpamAssasin,
Nigerian_Fraud, Enron), all of which share a usable common schema
(subject, body, label — some also have sender/receiver/date/urls, which
aren't used here). Cleans text, splits into train/val/test, fits a
tokenizer and label encoder on the training split only, and saves both
for inference-time reuse.

External validation datasets (Nazario, Nazario_5, Ling, TREC_05/06/07)
are NEVER loaded here — see email/evaluation/evaluate_external_validation.py,
which loads them separately and only for evaluation, preserving the
train/external-validation separation required by the spec.
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.email_config import (  # noqa: E402
    EMAIL_LABEL_ENCODER_PATH,
    EMAIL_TOKENIZER_PATH,
    RANDOM_STATE,
    RAW_LABEL_MAP,
    TEST_SIZE,
    TRAIN_DATASET_PATHS,
    VAL_SIZE,
)
from EMDTS.email.preprocessing.csv_loader import robust_read_csv  # noqa: E402
from EMDTS.email.preprocessing.text_cleaning import clean_email_text  # noqa: E402
from EMDTS.email.preprocessing.tokenizer_utils import (  # noqa: E402
    build_tokenizer,
    save_tokenizer,
    texts_to_padded_sequences,
)

REQUIRED_COLUMNS = {"subject", "body", "label"}


def load_single_dataset(name: str, path: str) -> pd.DataFrame:
    """
    Load one training CSV and reduce it to just subject/body/label
    (+ a source column for provenance/debugging), regardless of what
    other columns (sender, receiver, date, urls) it also has.

    Raises:
        FileNotFoundError: if the CSV doesn't exist at the expected path.
        ValueError: if it's missing subject/body/label.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Training dataset {name!r} not found at {path}. Place it in "
            f"emdts_dataset/email/ before running training."
        )

    df = robust_read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"{name} is missing required columns: {sorted(missing)}. "
            f"Available columns: {sorted(df.columns)}."
        )

    df = df[["subject", "body", "label"]].copy()
    df["source"] = name
    return df


def load_all_training_datasets() -> pd.DataFrame:
    """
    Load and concatenate all 4 training datasets into one combined
    DataFrame with columns: subject, body, label, source.
    """
    frames = []
    for name, path in TRAIN_DATASET_PATHS.items():
        df = load_single_dataset(name, path)
        print(f"  {name}: {len(df)} rows (label counts: "
              f"{df['label'].value_counts().to_dict()})")
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    return combined


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows with missing/invalid labels, map raw 0/1 labels to their
    canonical string names, and apply the full text-cleaning pipeline to
    every row's subject+body.

    Some source files (observed: TREC_05, TREC_06) have rows where
    unescaped quote characters in the body text shift columns, so a row
    can parse successfully but land garbage text in the label column
    instead of 0/1. pd.to_numeric(errors="coerce") turns any such
    non-numeric label into NaN so it gets dropped here rather than
    crashing the whole pipeline on df["label"].astype(int).
    """
    df = df.copy()
    n_before = len(df)

    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin(RAW_LABEL_MAP.keys())]

    n_dropped_bad_label = n_before - len(df)
    if n_dropped_bad_label > 0:
        print(f"  Dropped {n_dropped_bad_label} rows with missing/non-numeric/"
              f"out-of-range labels (likely CSV parsing artifacts from "
              f"unescaped characters in body text)")

    df["label_name"] = df["label"].map(RAW_LABEL_MAP)

    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")
    df["cleaned_text"] = df.apply(
        lambda row: clean_email_text(row["subject"], row["body"]), axis=1
    )
    # Drop rows that end up empty after cleaning (no usable signal).
    df = df[df["cleaned_text"].str.strip().str.len() > 0]

    return df.reset_index(drop=True)


def split_dataset(df: pd.DataFrame):
    """Stratified train/val/test split, preserving class balance across splits."""
    train_val_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["label_name"], random_state=RANDOM_STATE
    )
    train_df, val_df = train_test_split(
        train_val_df, test_size=VAL_SIZE, stratify=train_val_df["label_name"],
        random_state=RANDOM_STATE,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def prepare_training_data():
    """
    End-to-end preprocessing entry point used by the training script.

    Returns:
        dict with keys: X_train, y_train, X_val, y_val, X_test, y_test,
        tokenizer, encoder, train_df, val_df, test_df
    """
    print("Loading training datasets:")
    df = load_all_training_datasets()
    print(f"\nCombined raw dataset: {len(df)} rows")

    df = clean_dataset(df)
    print(f"After cleaning: {len(df)} rows")
    print(f"Label distribution:\n{df['label_name'].value_counts()}")

    train_df, val_df, test_df = split_dataset(df)
    print(f"\nTrain: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    tokenizer = build_tokenizer(train_df["cleaned_text"].tolist())
    save_tokenizer(tokenizer, EMAIL_TOKENIZER_PATH)
    print(f"Tokenizer fit on training split, vocabulary size: "
          f"{min(len(tokenizer.word_index), tokenizer.num_words or len(tokenizer.word_index))}")

    X_train = texts_to_padded_sequences(tokenizer, train_df["cleaned_text"].tolist())
    X_val = texts_to_padded_sequences(tokenizer, val_df["cleaned_text"].tolist())
    X_test = texts_to_padded_sequences(tokenizer, test_df["cleaned_text"].tolist())

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train_df["label_name"].values)
    y_val = encoder.transform(val_df["label_name"].values)
    y_test = encoder.transform(test_df["label_name"].values)

    os.makedirs(os.path.dirname(EMAIL_LABEL_ENCODER_PATH), exist_ok=True)
    joblib.dump(encoder, EMAIL_LABEL_ENCODER_PATH)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "tokenizer": tokenizer,
        "encoder": encoder,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
    }
