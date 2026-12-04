"""
data_preprocessing.py

Training-time preprocessing for the Website URL Feature Model (MLP).

Responsibilities:
    - Load the labeled feature spreadsheet (merged_features_final.xlsx).
    - Select and order columns to match the canonical FEATURE_COLUMNS.
    - Split into train / validation / test sets.
    - Fit a StandardScaler on the training set only, then apply it to all
      splits (prevents test-set leakage).
    - Fit a LabelEncoder on the target column.
    - Persist the scaler, label encoder, and feature order so that
      inference-time preprocessing (website/inference/url_mlp_inference.py)
      uses the exact same transformation as training.

This module does NOT build or train the model — see
website/training/train_url_mlp.py for that.
"""

import json
import os
import sys
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Insert the PARENT of EMDTS/ (not EMDTS/ itself) onto sys.path, and import
# everything as "EMDTS.<pkg>...". This is deliberate: EMDTS/email/ would
# otherwise shadow Python's standard library `email` module the moment
# EMDTS/ is on sys.path, breaking anything (ours or a dependency's) that
# does `import email` for the rest of the process.
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.website_config import (  # noqa: E402
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    RANDOM_STATE,
    RAW_COLUMN_ALIASES,
    SUPPLEMENTARY_URL_EXTRACTED_CSV,
    TEST_SIZE,
    VAL_SIZE,
    WEBSITE_MLP_FEATURE_ORDER_PATH,
    WEBSITE_MLP_LABEL_ENCODER_PATH,
    WEBSITE_MLP_SCALER_PATH,
)


def load_dataset(xlsx_path: str) -> pd.DataFrame:
    """
    Load the URL features dataset from an Excel file.

    Args:
        xlsx_path: Path to merged_features_final.xlsx.

    Returns:
        A pandas DataFrame containing at least FEATURE_COLUMNS + LABEL_COLUMN.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if any required column is missing.
    """
    if not os.path.exists(xlsx_path):
        raise FileNotFoundError(
            f"Dataset not found at {xlsx_path}. Place merged_features_final.xlsx "
            f"in datasets/website/url/ before running training."
        )

    df = pd.read_excel(xlsx_path)

    # Normalize column names defensively (spreadsheets often have
    # inconsistent casing/whitespace) without silently guessing mappings.
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    # Rename known raw spreadsheet column names to their canonical
    # FEATURE_COLUMNS equivalents (see RAW_COLUMN_ALIASES in
    # configs/website_config.py) — this is an explicit, reviewed mapping,
    # not a silent guess.
    df = df.rename(columns=RAW_COLUMN_ALIASES)

    required_columns = set(FEATURE_COLUMNS + [LABEL_COLUMN])
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}. "
            f"Available columns: {sorted(df.columns)}. "
            f"Check that merged_features_final.xlsx matches the canonical "
            f"feature schema defined in configs/website_config.py, or add "
            f"an entry to RAW_COLUMN_ALIASES if this is just a naming "
            f"difference."
        )

    # Explicitly drop random_domain if present in the raw file — it is
    # permanently excluded from the model regardless of what the source
    # spreadsheet contains.
    if "random_domain" in df.columns:
        df = df.drop(columns=["random_domain"])

    return df


def load_supplementary_url_dataset() -> pd.DataFrame:
    """
    Load the supplementary URL dataset (already run through
    build_supplementary_url_dataset.py, so its features are already in
    canonical FEATURE_COLUMNS order and consistent with the live
    extraction pipeline — no column-alias handling needed here, unlike
    load_dataset(), since we control this file's schema ourselves).

    Returns an empty DataFrame (with a printed note) if the extracted CSV
    isn't present yet — this data is an enhancement, not a hard
    requirement, so training can still proceed with merged_features_final.xlsx
    alone if the user hasn't run the extraction script yet.
    """
    if not os.path.exists(SUPPLEMENTARY_URL_EXTRACTED_CSV):
        print(f"  NOTE: supplementary URL dataset not found at "
              f"{SUPPLEMENTARY_URL_EXTRACTED_CSV} — training will proceed on "
              f"merged_features_final.xlsx only. Run "
              f"build_supplementary_url_dataset.py first to include it.")
        return pd.DataFrame(columns=FEATURE_COLUMNS + [LABEL_COLUMN])

    df = pd.read_csv(SUPPLEMENTARY_URL_EXTRACTED_CSV)
    df = df.rename(columns={"label": LABEL_COLUMN})
    df = df[FEATURE_COLUMNS + [LABEL_COLUMN]]
    print(f"  supplementary_urls: {len(df)} rows "
          f"(label counts: {df[LABEL_COLUMN].value_counts().to_dict()})")
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning: coerce feature columns to numeric, drop rows with
    missing labels, and impute missing/invalid feature values with the
    column median (median is robust to the -1 "unknown" sentinels used
    by the DNS/WHOIS extractors).
    """
    df = df.copy()
    df = df.dropna(subset=[LABEL_COLUMN])

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].fillna(df[FEATURE_COLUMNS].median())

    return df.reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split into train / validation / test sets using stratified sampling on
    the label column, so class balance is preserved across splits.

    Returns:
        (train_df, val_df, test_df)
    """
    train_val_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df[LABEL_COLUMN],
        random_state=RANDOM_STATE,
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=VAL_SIZE,
        stratify=train_val_df[LABEL_COLUMN],
        random_state=RANDOM_STATE,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def fit_and_apply_scaler(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit a StandardScaler on the training split only, then transform all
    three splits. Returns the transformed feature arrays plus the fitted
    scaler (to be saved for inference-time reuse).
    """
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[FEATURE_COLUMNS].values)
    X_val = scaler.transform(val_df[FEATURE_COLUMNS].values)
    X_test = scaler.transform(test_df[FEATURE_COLUMNS].values)
    return X_train, X_val, X_test, scaler


def fit_and_apply_label_encoder(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, LabelEncoder]:
    """
    Fit a LabelEncoder on the training split's labels, then transform all
    three splits. Returns the encoded label arrays plus the fitted encoder.
    """
    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train_df[LABEL_COLUMN].values)
    y_val = encoder.transform(val_df[LABEL_COLUMN].values)
    y_test = encoder.transform(test_df[LABEL_COLUMN].values)
    return y_train, y_val, y_test, encoder


def save_preprocessing_artifacts(scaler: StandardScaler, encoder: LabelEncoder) -> None:
    """
    Persist the fitted scaler, label encoder, and canonical feature order
    to disk so inference-time code uses identical preprocessing.
    """
    os.makedirs(os.path.dirname(WEBSITE_MLP_SCALER_PATH), exist_ok=True)
    joblib.dump(scaler, WEBSITE_MLP_SCALER_PATH)
    joblib.dump(encoder, WEBSITE_MLP_LABEL_ENCODER_PATH)

    with open(WEBSITE_MLP_FEATURE_ORDER_PATH, "w") as f:
        json.dump(
            {
                "feature_columns": FEATURE_COLUMNS,
                "label_classes": encoder.classes_.tolist(),
            },
            f,
            indent=2,
        )


def prepare_training_data(xlsx_path: str):
    """
    End-to-end preprocessing entry point used by the training script.
    Combines merged_features_final.xlsx with the supplementary URL
    dataset (see load_supplementary_url_dataset) if it's been built —
    added specifically to address a real-world generalization gap found
    in testing (legitimate URLs scoring phishing_probability = 1.0).

    Returns:
        dict with keys: X_train, y_train, X_val, y_val, X_test, y_test,
        scaler, encoder, train_df, val_df, test_df
    """
    print("Loading merged_features_final.xlsx:")
    original_df = load_dataset(xlsx_path)
    print(f"  merged_features_final: {len(original_df)} rows")

    print("Loading supplementary URL dataset:")
    supplementary_df = load_supplementary_url_dataset()

    df = pd.concat([original_df, supplementary_df], ignore_index=True)
    print(f"\nCombined dataset: {len(df)} rows")

    df = clean_dataset(df)
    train_df, val_df, test_df = split_dataset(df)

    X_train, X_val, X_test, scaler = fit_and_apply_scaler(train_df, val_df, test_df)
    y_train, y_val, y_test, encoder = fit_and_apply_label_encoder(
        train_df, val_df, test_df
    )

    save_preprocessing_artifacts(scaler, encoder)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
        "encoder": encoder,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
    }
