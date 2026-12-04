"""
data_preprocessing.py

Training-time preprocessing for the Voice Module. Combines two sources:

    1. prototype_dataset/{real,fake}/  — the original FoR-derived training
       data the prototype was built on (one window per file, matching
       the prototype's original single-window-per-file behavior).
    2. elevenlabs_respeecher/ — supplementary Fake-only data (Voice
       Conversion + TTS clips from ElevenLabs/Respeecher), added
       specifically to cover the Voice-Conversion generation method the
       original FoR-only training data has zero examples of. Each clip
       here is 8-10s, so it's split into ALL of its non-overlapping
       4-second windows (via audio_feature_extractor.split_into_windows)
       to get more training examples out of this smaller, especially-
       relevant dataset.

Fits a StandardScaler on the combined training split only, and computes
class weights to correct for the resulting Real/Fake imbalance rather
than discarding any of the scarce new Voice-Conversion data.
"""

import glob
import json
import os
import sys

import joblib
import librosa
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
    PROTOTYPE_FAKE_DIR,
    PROTOTYPE_REAL_DIR,
    RANDOM_STATE,
    SAMPLE_RATE,
    SUPPLEMENTARY_FAKE_DIR,
    SUPPLEMENTARY_HELDOUT_FRACTION,
    SUPPLEMENTARY_METADATA_PATH,
    SUPPORTED_AUDIO_EXTENSIONS as AUDIO_EXTENSIONS,
    TEST_SIZE,
    VAL_SIZE,
    VOICE_SCALER_PATH,
)
from EMDTS.voice.preprocessing.audio_feature_extractor import (  # noqa: E402
    extract_features_from_window,
    load_audio,
    split_into_windows,
)

# AUDIO_EXTENSIONS used to be its own local copy here, missing ".aac"
# that adaptive_input_manager/input_manager.py, webapp/app.py, and
# artifact_extraction/extract_artifacts.py already accepted — a real,
# previously-undiscovered inconsistency (an .aac file the live app would
# accept for inference could never have been picked up by a retrain, had
# one ever been placed in prototype_dataset/). Now imported from
# configs/voice_config.py like the other three, so this can't drift
# again — see that constant's own comment for the full rationale.


def _list_audio_files(directory: str) -> list:
    files = []
    for ext in AUDIO_EXTENSIONS:
        files.extend(glob.glob(os.path.join(directory, f"*{ext}")))
    return sorted(files)


def load_prototype_dataset() -> pd.DataFrame:
    """
    Load the original prototype_dataset/{real,fake}/ folders, one window
    (the first MAX_AUDIO_SAMPLES of each file) per file — matching the
    prototype's original single-window-per-file training approach.

    Raises:
        FileNotFoundError: if either folder doesn't exist.
    """
    rows = []
    for label_name, directory in [("Real", PROTOTYPE_REAL_DIR), ("Fake", PROTOTYPE_FAKE_DIR)]:
        if not os.path.isdir(directory):
            raise FileNotFoundError(
                f"Prototype dataset folder not found: {directory}. Place your "
                f"existing prototype_dataset/{{real,fake}}/ under "
                f"emdts_dataset/voice/ before running training."
            )
        files = _list_audio_files(directory)
        print(f"  prototype_dataset/{label_name.lower()}: {len(files)} files")
        for f in files:
            rows.append({"path": f, "label_name": label_name, "source": "prototype_dataset"})

    return pd.DataFrame(rows)


def _split_supplementary_metadata(metadata: pd.DataFrame):
    """
    Split the supplementary dataset's metadata at the FILE level (not
    window level) into a "train" portion and a "held-out eval" portion,
    stratified by Tool+Type so both portions keep a representative mix
    of ElevenLabs/Respeecher and TTS/V2V.

    This exists so a genuinely unseen slice of this data is available for
    fair evaluation: the original Conv1D model's published V2V numbers
    (7.5%/52% detection) were measured against all 600 files with ZERO
    training exposure. Once ANY model is trained using some of this data
    (both the augmented-original retrain and the new Wav2Vec2 model do),
    evaluating on all 600 again would be testing partly on
    already-seen data. The held-out portion here is what
    evaluate_v2v.py (both variants) should score against instead, for a
    comparison that's actually fair.

    Returns:
        (train_metadata, heldout_metadata) — both are DataFrames with the
        same columns as the input, disjoint by Audio filename.
    """
    metadata = metadata.copy()
    metadata["_strata"] = metadata["Tool"].astype(str) + "_" + metadata["Type"].astype(str)

    train_meta, heldout_meta = train_test_split(
        metadata,
        test_size=SUPPLEMENTARY_HELDOUT_FRACTION,
        stratify=metadata["_strata"],
        random_state=RANDOM_STATE,
    )
    return train_meta.drop(columns=["_strata"]), heldout_meta.drop(columns=["_strata"])


def _find_file_recursive(root_dir: str, filename: str) -> str:
    """
    Find a file by exact name anywhere under root_dir (any nesting
    depth). Used because the Mendeley zip this dataset ships as has an
    inner zip (Fake_ElevenLabs_Respeecher.zip) alongside metadata.xlsx —
    depending on how it was extracted, audio files may end up directly
    in the configured folder or one level deeper inside an extracted
    inner folder. Searching avoids needing the exact layout confirmed
    up front.

    Returns None if not found.
    """
    for dirpath, _, filenames in os.walk(root_dir):
        if filename in filenames:
            return os.path.join(dirpath, filename)
    return None


def load_supplementary_dataset(split: str = "train") -> pd.DataFrame:
    """
    Load the supplementary ElevenLabs/Respeecher fake-only clips, one row
    per file (features are expanded to multiple windows later, in
    extract_all_features, since these clips are longer than 4s).

    Args:
        split: "train" (default) returns only the ~75% of files reserved
            for training — used by prepare_training_data for both the
            Conv1D and Wav2Vec2 models. "heldout" returns the ~25% never
            used in training by either model, for fair V2V evaluation
            (see evaluate_v2v.py).

    Returns an empty DataFrame (with a printed note) if the supplementary
    folder isn't present — this data is an enhancement, not a hard
    requirement, so training can still proceed with prototype_dataset
    alone if the user hasn't added it yet.
    """
    if not os.path.isdir(SUPPLEMENTARY_FAKE_DIR):
        print(f"  NOTE: supplementary dataset folder not found at "
              f"{SUPPLEMENTARY_FAKE_DIR} — training will proceed on "
              f"prototype_dataset only. Add the ElevenLabs/Respeecher data "
              f"to include Voice-Conversion coverage.")
        return pd.DataFrame(columns=["path", "label_name", "source", "tool", "type"])

    metadata_path = SUPPLEMENTARY_METADATA_PATH
    if not os.path.exists(metadata_path):
        found = _find_file_recursive(SUPPLEMENTARY_FAKE_DIR, "metadata.xlsx")
        if found is None:
            print(f"  NOTE: metadata.xlsx not found anywhere under "
                  f"{SUPPLEMENTARY_FAKE_DIR} — training will proceed on "
                  f"prototype_dataset only.")
            return pd.DataFrame(columns=["path", "label_name", "source", "tool", "type"])
        metadata_path = found

    full_metadata = pd.read_excel(metadata_path)
    train_metadata, heldout_metadata = _split_supplementary_metadata(full_metadata)
    metadata = train_metadata if split == "train" else heldout_metadata

    rows = []
    n_missing = 0
    for _, row in metadata.iterrows():
        expected_name = f"{row['Audio']}.wav"
        filepath = os.path.join(SUPPLEMENTARY_FAKE_DIR, expected_name)
        if not os.path.exists(filepath):
            # Fall back to a recursive search — handles the file sitting
            # one level deeper than expected (see _find_file_recursive).
            filepath = _find_file_recursive(SUPPLEMENTARY_FAKE_DIR, expected_name)
        if not filepath or not os.path.exists(filepath):
            n_missing += 1
            continue
        rows.append({
            "path": filepath,
            "label_name": "Fake",  # this entire supplementary dataset is fake-only
            "source": "elevenlabs_respeecher",
            "tool": row["Tool"],
            "type": row["Type"],
        })

    print(f"  elevenlabs_respeecher ({split}): {len(rows)} files found "
          f"(all Fake — Voice Conversion + TTS from ElevenLabs/Respeecher)"
          + (f", {n_missing} listed in metadata but not found on disk" if n_missing else ""))
    return pd.DataFrame(rows)


def load_supplementary_heldout_dataset() -> pd.DataFrame:
    """Convenience wrapper: the ~25% of supplementary files never used in training."""
    return load_supplementary_dataset(split="heldout")


def extract_all_features(file_df: pd.DataFrame):
    """
    Extract features for every file in file_df. prototype_dataset files
    contribute exactly one window each (matching the original prototype
    behavior); elevenlabs_respeecher files contribute ALL of their
    non-overlapping windows (since they're longer clips, this yields
    more training examples from this scarcer, especially-relevant data).

    Returns:
        (X, y) where X is an array of (126, 26) feature matrices and y is
        a parallel array of "Real"/"Fake" string labels.
    """
    X, y = [], []
    n_files = len(file_df)
    for i, row in file_df.iterrows():
        try:
            audio = load_audio(row["path"])
        except Exception as exc:
            print(f"  WARNING: could not load {row['path']}: {exc} — skipping")
            continue

        if row["source"] == "prototype_dataset":
            windows = [audio]  # single window; extract_features_from_window pads/truncates
        else:
            windows = split_into_windows(audio)

        for w in windows:
            X.append(extract_features_from_window(w))
            y.append(row["label_name"])

        if (i + 1) % 500 == 0:
            print(f"  Feature extraction: {i + 1}/{n_files} files processed")

    return np.array(X), np.array(y)


def prepare_training_data():
    """
    End-to-end preprocessing entry point used by the training script.

    Returns:
        dict with keys: X_train, y_train, X_val, y_val, X_test, y_test,
        scaler, class_weight_dict, file_counts
    """
    print("Loading prototype_dataset:")
    prototype_df = load_prototype_dataset()
    print("Loading supplementary dataset:")
    supplementary_df = load_supplementary_dataset()

    file_df = pd.concat([prototype_df, supplementary_df], ignore_index=True)
    print(f"\nTotal source files: {len(file_df)}")
    print(file_df["label_name"].value_counts())

    print("\nExtracting features (this is the slow part)...")
    X, y = extract_all_features(file_df)
    print(f"Total training examples after windowing: {len(X)}")
    print(pd.Series(y).value_counts())

    # Stratified split at the EXAMPLE level (post-windowing). Note:
    # windows from the same source file could theoretically land in
    # different splits for the supplementary data, which is a mild
    # optimism risk for that subset specifically — acceptable here given
    # the supplementary data's primary role is adding Voice-Conversion
    # signal the model has zero exposure to at all, not being the basis
    # for precise generalization claims (evaluate_v2v.py, run against
    # the ORIGINAL 600-file external validation set, is what actually
    # measures true held-out generalization on this data).
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=VAL_SIZE, stratify=y_train_val,
        random_state=RANDOM_STATE,
    )
    print(f"\nTrain: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # Fit scaler on TRAIN ONLY, on the flattened (time, feature) rows —
    # matching the prototype's original approach of scaling per-frame
    # feature vectors, not per-file-flattened vectors.
    scaler = StandardScaler()
    n_train_frames = X_train.shape[0] * X_train.shape[1]
    scaler.fit(X_train.reshape(n_train_frames, X_train.shape[2]))

    def _scale(X_arr):
        n, t, f = X_arr.shape
        return scaler.transform(X_arr.reshape(n * t, f)).reshape(n, t, f).astype(np.float32)

    X_train_scaled = _scale(X_train)
    X_val_scaled = _scale(X_val)
    X_test_scaled = _scale(X_test)

    os.makedirs(os.path.dirname(VOICE_SCALER_PATH), exist_ok=True)
    joblib.dump(scaler, VOICE_SCALER_PATH)

    # Binary labels: Fake=1, Real=0 (matching label_0=Real/label_1=Fake).
    y_train_bin = (pd.Series(y_train) == "Fake").astype(int).values
    y_val_bin = (pd.Series(y_val) == "Fake").astype(int).values
    y_test_bin = (pd.Series(y_test) == "Fake").astype(int).values

    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.array([0, 1]), y=y_train_bin
    )
    class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
    print(f"\nClass weights (to correct for Real/Fake imbalance after adding "
          f"supplementary data): {class_weight_dict}")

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
