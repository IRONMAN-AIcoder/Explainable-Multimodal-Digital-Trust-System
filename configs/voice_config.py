"""
voice_config.py

Central configuration for the Voice Module (Conv1D deepfake-voice
classifier). Values under "PROTOTYPE ARCHITECTURE / FEATURE SETTINGS"
below are copied EXACTLY from the user's already-validated prototype
(preprocessing_config.json + prototype_training.ipynb) — per spec, this
baseline must remain unchanged. Nothing here alters the model shape,
feature extraction, or hyperparameters that made the original prototype
work; this file only wires the existing prototype into the same
config-driven, modular structure as the Website and Email modules, and
adds settings for the multi-window inference approach and the
supplementary ElevenLabs/Respeecher training data.
"""

import os

from EMDTS.configs.common_config import EMDTS_DATASET_ROOT, PROJECT_ROOT

# ---------------------------------------------------------------------------
# PROTOTYPE ARCHITECTURE / FEATURE SETTINGS — copied verbatim from
# preprocessing_config.json. Do not change without explicit request; the
# baseline Conv1D architecture was already implemented and validated.
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000
DURATION = 4
MAX_AUDIO_SAMPLES = 64000
N_MFCC = 13
N_CHROMA = 12
N_FFT = 2048
HOP_LENGTH = 512
TIME_STEPS = 126
NUMBER_OF_FEATURES = 26
CLASSIFICATION_THRESHOLD = 0.5

# label_0 = Real, label_1 = Fake, exactly as in the original config.
CLASS_NAMES = ["Real", "Fake"]
RAW_LABEL_MAP = {0: "Real", 1: "Fake"}

MODEL_NAME_VOICE_CONV1D = "Voice Conv1D"

# ---------------------------------------------------------------------------
# Dataset paths
#
# Fixed layout per spec: emdts_dataset/voice/prototype_dataset/{real,fake}/
# Supplementary data (new, not in the original fixed structure): a flat
# folder of ElevenLabs/Respeecher fake-only clips + their metadata.xlsx,
# added specifically to cover the Voice-Conversion (V2V) generation
# method the original FoR-only training data has zero examples of (see
# the external-validation finding: FoR-trained model caught only 6.7% of
# ElevenLabs V2V clips vs 34% of ElevenLabs TTS clips, because FoR is
# 100% TTS-sourced).
# ---------------------------------------------------------------------------
VOICE_DATASET_DIR = os.path.join(EMDTS_DATASET_ROOT, "voice")
PROTOTYPE_DATASET_DIR = os.path.join(VOICE_DATASET_DIR, "prototype_dataset")
PROTOTYPE_REAL_DIR = os.path.join(PROTOTYPE_DATASET_DIR, "real")
PROTOTYPE_FAKE_DIR = os.path.join(PROTOTYPE_DATASET_DIR, "fake")

SUPPLEMENTARY_FAKE_DIR = os.path.join(VOICE_DATASET_DIR, "Fake_ElevenLabs_Respeecher")
SUPPLEMENTARY_METADATA_PATH = os.path.join(SUPPLEMENTARY_FAKE_DIR, "metadata.xlsx")

# Fraction of the 600 ElevenLabs/Respeecher files reserved ONLY for
# evaluation — never used in training by either the augmented-original
# Conv1D model or the new Wav2Vec2 model, so there's a genuinely unseen
# slice both can be fairly compared against (see
# voice/preprocessing/data_preprocessing.py's load_supplementary_dataset
# and voice/evaluation/evaluate_v2v.py).
SUPPLEMENTARY_HELDOUT_FRACTION = 0.25

# ---------------------------------------------------------------------------
# Model / artifact output paths
# ---------------------------------------------------------------------------
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
VOICE_MODEL_PATH = os.path.join(MODELS_DIR, "voice_conv1d.keras")
VOICE_SCALER_PATH = os.path.join(MODELS_DIR, "voice_conv1d_scaler.joblib")
VOICE_TRAINING_HISTORY_PATH = os.path.join(MODELS_DIR, "voice_conv1d_training_history.json")

# ---------------------------------------------------------------------------
# Evaluation / output paths
# ---------------------------------------------------------------------------
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
VOICE_EVAL_DIR = os.path.join(OUTPUTS_DIR, "voice_conv1d_evaluation")
VOICE_SUPPLEMENTARY_EVAL_DIR = os.path.join(OUTPUTS_DIR, "voice_conv1d_v2v_evaluation")

# ---------------------------------------------------------------------------
# Train / validation / test split
# ---------------------------------------------------------------------------
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # fraction of the remaining (non-test) data
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Training hyperparameters
#
# The MODEL ARCHITECTURE itself (3x Conv1D+BatchNorm+MaxPool+Dropout
# blocks, L2 reg, GlobalAveragePooling1D, Dense(128)+Dropout(0.4),
# sigmoid) is reproduced exactly from prototype_training.ipynb in
# voice/models/conv1d_model.py — not redesigned. These are just the
# training-loop settings (epochs/batch size/etc.), also matching what
# the prototype already used successfully.
# ---------------------------------------------------------------------------
BATCH_SIZE = 64
EPOCHS = 50
EARLY_STOPPING_PATIENCE = 7
REDUCE_LR_PATIENCE = 3
REDUCE_LR_FACTOR = 0.5
REDUCE_LR_MIN_LR = 1e-6
LEARNING_RATE = 1e-3

# ---------------------------------------------------------------------------
# Multi-window inference (see voice/inference/voice_conv1d_inference.py)
#
# Rather than only classifying the first 4 seconds of a clip (the
# prototype's original behavior) or forcing the model to accept variable-
# length input (which would let a short fake segment get diluted by
# GlobalAveragePooling1D across a long clip), inference splits any input
# into independent MAX_AUDIO_SAMPLES-length windows, runs the UNCHANGED
# model on each, and reports both the aggregate verdict and the
# per-window breakdown.
# ---------------------------------------------------------------------------
MIN_WINDOW_SECONDS = 0.5  # windows shorter than this (e.g. a tiny trailing
                          # fragment) are dropped rather than padded and scored

# ---------------------------------------------------------------------------
# Wav2Vec2-based supplementary model
#
# A SEPARATE model from the original Conv1D baseline above — not a
# replacement. Added specifically to address the Voice-Conversion
# generalization gap measured against the original model (6.7% detection
# on ElevenLabs V2V clips). Uses a frozen, pretrained Wav2Vec2-base
# backbone (PyTorch — transformers v5+ dropped TensorFlow support, see
# voice/preprocessing/wav2vec2_feature_extractor.py for details) as a
# feature extractor, with a small newly-trained Keras classifier head on
# top. If this doesn't outperform the original model on the V2V
# evaluation, the project reverts to the original Conv1D+MFCC baseline —
# this is why the two models are kept fully separate (different file
# names, different artifacts) rather than one replacing the other.
# ---------------------------------------------------------------------------
WAV2VEC2_MODEL_NAME = os.environ.get("WAV2VEC2_MODEL_NAME", "facebook/wav2vec2-base")
# Apache 2.0, ~95M params, frozen. Defaults to the Hugging Face Hub ID
# (auto-downloaded), but can be pointed at a local directory instead —
# e.g. if a notebook environment can't reach huggingface.co — by setting
# the WAV2VEC2_MODEL_NAME env var to a local path containing config.json
# + model.safetensors (or pytorch_model.bin) before running training or
# inference:
#     export WAV2VEC2_MODEL_NAME=/kaggle/working/wav2vec2-base-local
WAV2VEC2_HIDDEN_SIZE = 768
WAV2VEC2_POOLED_DIM = WAV2VEC2_HIDDEN_SIZE * 2  # mean + std pooling, concatenated

WAV2VEC2_CLASSIFIER_MODEL_PATH = os.path.join(MODELS_DIR, "voice_wav2vec2_classifier.keras")
WAV2VEC2_SCALER_PATH = os.path.join(MODELS_DIR, "voice_wav2vec2_scaler.joblib")
WAV2VEC2_TRAINING_HISTORY_PATH = os.path.join(
    MODELS_DIR, "voice_wav2vec2_training_history.json"
)

# Cached embeddings (extracting via the frozen backbone is the slow part;
# cache to disk once so repeated training-head experiments don't re-pay
# that cost every run).
WAV2VEC2_EMBEDDING_CACHE_DIR = os.path.join(VOICE_DATASET_DIR, "_wav2vec2_embedding_cache")

WAV2VEC2_EVAL_DIR = os.path.join(OUTPUTS_DIR, "voice_wav2vec2_evaluation")
WAV2VEC2_V2V_EVAL_DIR = os.path.join(OUTPUTS_DIR, "voice_wav2vec2_v2v_evaluation")

WAV2VEC2_DENSE_UNITS = 128
WAV2VEC2_DROPOUT_RATE = 0.4
WAV2VEC2_L2_REG = 0.001
WAV2VEC2_LEARNING_RATE = 1e-3
WAV2VEC2_BATCH_SIZE = 32
WAV2VEC2_EPOCHS = 40
WAV2VEC2_EARLY_STOPPING_PATIENCE = 6

MODEL_NAME_VOICE_WAV2VEC2 = "Voice Wav2Vec2 Classifier"

# ---------------------------------------------------------------------------
# Single source of truth for which audio file extensions this project
# accepts — for live-upload validation (adaptive_input_manager/
# input_manager.py, webapp/app.py), embedded-attachment discovery
# (artifact_extraction/extract_artifacts.py), AND for scanning
# prototype_dataset/{real,fake}/ at training time
# (voice/preprocessing/data_preprocessing.py's _list_audio_files). These
# four used to each hardcode their own separate copy of this tuple, and
# had already drifted out of sync with each other (data_preprocessing.py
# was missing ".aac") — a real, previously-undiscovered inconsistency
# between what the live app accepted and what a retrain would actually
# pick up from the training folders. All four now import this one tuple
# instead, so that can't happen again.
#
# This list is about what an upload is *labeled* as, not a guarantee any
# given extension decodes successfully — voice/preprocessing/
# audio_feature_extractor.py's load_audio() is what actually determines
# that, by trying librosa's primary backend first (natively handles
# .wav/.flac/.ogg, and modern libsndfile's own .mp3 support) and falling
# back to ffmpeg for anything else (needed for .m4a/.aac depending on the
# installed libsndfile version, and always for .mpeg/.mpg) — see that
# function's own docstring for why extension alone was never a reliable
# signal of what's actually decodable.
SUPPORTED_AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".mpeg", ".mpg")
