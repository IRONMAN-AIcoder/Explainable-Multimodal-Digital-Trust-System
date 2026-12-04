"""
data_preprocessing.py (wav2vec2 variant)

Training-time preprocessing for the Wav2Vec2-based supplementary Voice
model. Reuses the same two data sources as the original Conv1D model
(prototype_dataset/{real,fake}/ + elevenlabs_respeecher/), but extracts
Wav2Vec2 embeddings instead of MFCC/Chroma/ZCR features.

Embedding extraction (via the frozen PyTorch backbone) is the slow part
of this pipeline, so every file's embeddings are cached to disk after
first extraction — re-running preprocessing (e.g. to try different
train/val/test splits or head hyperparameters) reuses the cache instead
of re-running the backbone.
"""

import hashlib
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.voice_config import (  # noqa: E402
    RANDOM_STATE,
    TEST_SIZE,
    VAL_SIZE,
    WAV2VEC2_EMBEDDING_CACHE_DIR,
    WAV2VEC2_SCALER_PATH,
)
from EMDTS.voice.preprocessing.audio_feature_extractor import (  # noqa: E402
    load_audio,
    split_into_windows,
)
from EMDTS.voice.preprocessing.data_preprocessing import (  # noqa: E402
    load_prototype_dataset,
    load_supplementary_dataset,
)
from EMDTS.voice.preprocessing.wav2vec2_feature_extractor import (  # noqa: E402
    extract_embedding_from_window,
)


def _cache_path_for_file(file_path: str) -> str:
    """Deterministic cache filename for a given source audio file."""
    digest = hashlib.sha1(file_path.encode("utf-8")).hexdigest()[:16]
    base = os.path.splitext(os.path.basename(file_path))[0]
    safe_base = "".join(c if c.isalnum() else "_" for c in base)[:40]
    return os.path.join(WAV2VEC2_EMBEDDING_CACHE_DIR, f"{safe_base}_{digest}.npz")


def get_embeddings_for_file(file_path: str, multi_window: bool) -> np.ndarray:
    """
    Return the Wav2Vec2 embedding(s) for one source file, using the disk
    cache if present, extracting (and caching) otherwise.

    Args:
        file_path: Path to the audio file.
        multi_window: If True, split the file into all its non-overlapping
            windows and return one embedding per window (used for the
            longer elevenlabs_respeecher clips). If False, use the whole
            file as one window (matching the original prototype's
            single-window-per-file approach for prototype_dataset).

    Returns:
        Array of shape (n_windows, 1536).
    """
    cache_path = _cache_path_for_file(file_path)
    if os.path.exists(cache_path):
        return np.load(cache_path)["embeddings"]

    audio = load_audio(file_path)
    windows = split_into_windows(audio) if multi_window else [audio]
    embeddings = np.stack([extract_embedding_from_window(w) for w in windows], axis=0)

    os.makedirs(WAV2VEC2_EMBEDDING_CACHE_DIR, exist_ok=True)
    np.savez_compressed(cache_path, embeddings=embeddings)
    return embeddings


def extract_all_embeddings(file_df: pd.DataFrame):
    """
    Extract (or load cached) Wav2Vec2 embeddings for every file in
    file_df. Mirrors data_preprocessing.extract_all_features's windowing
    convention: prototype_dataset files contribute one window each,
    elevenlabs_respeecher files contribute all of their windows.

    Returns:
        (X, y): X is (n_examples, 1536), y is parallel "Real"/"Fake" labels.
    """
    X, y = [], []
    n_files = len(file_df)
    for i, row in file_df.iterrows():
        multi_window = row["source"] != "prototype_dataset"
        try:
            embeddings = get_embeddings_for_file(row["path"], multi_window)
        except Exception as exc:
            print(f"  WARNING: could not process {row['path']}: {exc} — skipping")
            continue

        for emb in embeddings:
            X.append(emb)
            y.append(row["label_name"])

        if (i + 1) % 200 == 0:
            print(f"  Embedding extraction: {i + 1}/{n_files} files processed")

    return np.array(X), np.array(y)


def prepare_training_data():
    """
    End-to-end preprocessing entry point used by the training script.

    Returns:
        dict with keys: X_train, y_train, X_val, y_val, X_test, y_test,
        scaler, class_weight_dict
    """
    print("Loading prototype_dataset:")
    prototype_df = load_prototype_dataset()
    print("Loading supplementary dataset:")
    supplementary_df = load_supplementary_dataset()

    file_df = pd.concat([prototype_df, supplementary_df], ignore_index=True)
    print(f"\nTotal source files: {len(file_df)}")
    print(file_df["label_name"].value_counts())

    print(f"\nExtracting Wav2Vec2 embeddings (cached to "
          f"{WAV2VEC2_EMBEDDING_CACHE_DIR} — reruns will be fast)...")
    X, y = extract_all_embeddings(file_df)
    print(f"Total training examples after windowing: {len(X)}")
    print(pd.Series(y).value_counts())

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=VAL_SIZE, stratify=y_train_val,
        random_state=RANDOM_STATE,
    )
    print(f"\nTrain: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    os.makedirs(os.path.dirname(WAV2VEC2_SCALER_PATH), exist_ok=True)
    joblib.dump(scaler, WAV2VEC2_SCALER_PATH)

    y_train_bin = (pd.Series(y_train) == "Fake").astype(int).values
    y_val_bin = (pd.Series(y_val) == "Fake").astype(int).values
    y_test_bin = (pd.Series(y_test) == "Fake").astype(int).values

    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.array([0, 1]), y=y_train_bin
    )
    class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
    print(f"\nClass weights: {class_weight_dict}")

    return {
        "X_train": X_train_scaled,
        "y_train": y_train_bin,
        "X_val": X_val_scaled,
        "y_val": y_val_bin,
        "X_test": X_test_scaled,
        "y_test": y_test_bin,
        "scaler": scaler,
        "class_weight_dict": class_weight_dict,
    }
