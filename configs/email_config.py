"""
email_config.py

Central configuration for the Email Module (BiLSTM classifier over
Subject+Body text, predicting Legitimate / Phishing — binary; see
CLASS_NAMES below for why this isn't 3-way as originally spec'd).

All paths and hyperparameters used across the Email Module's
preprocessing, training, inference, and evaluation are defined here.
"""

import os

from EMDTS.configs.common_config import EMDTS_DATASET_ROOT, PROJECT_ROOT

# ---------------------------------------------------------------------------
# Dataset paths — fixed layout: emdts_dataset/email/<name>.csv
# ---------------------------------------------------------------------------
EMAIL_DATASET_DIR = os.path.join(EMDTS_DATASET_ROOT, "email")
EMAIL_ARCHIVE_DIR = os.path.join(EMAIL_DATASET_DIR, "archive")

# Training datasets (per spec — this separation must always be maintained).
# Training datasets (per spec — this separation must always be maintained).
# All four share a usable common schema: subject, body, label (0/1).
# Note: file is "SpamAssasin.csv" (one 's') on disk, not "SpamAssassin.csv".
TRAIN_DATASET_PATHS = {
    "CEAS_08": os.path.join(EMAIL_DATASET_DIR, "CEAS_08.csv"),
    "SpamAssasin": os.path.join(EMAIL_DATASET_DIR, "SpamAssasin.csv"),
    "Nigerian_Fraud": os.path.join(EMAIL_DATASET_DIR, "Nigerian_Fraud.csv"),
    "Enron": os.path.join(EMAIL_DATASET_DIR, "Enron.csv"),
    "Feedback_Reviewed": os.path.join(EMAIL_DATASET_DIR, "Feedback_Reviewed.csv"),
}

# External validation datasets (never trained on — held out for
# generalization testing per spec).
EXTERNAL_VALIDATION_DATASET_PATHS = {
    "Nazario": os.path.join(EMAIL_DATASET_DIR, "Nazario.csv"),
    "Nazario_5": os.path.join(EMAIL_DATASET_DIR, "Nazario_5.csv"),
    "Ling": os.path.join(EMAIL_DATASET_DIR, "Ling.csv"),
    "TREC_05": os.path.join(EMAIL_DATASET_DIR, "TREC_05.csv"),
    "TREC_06": os.path.join(EMAIL_DATASET_DIR, "TREC_06.csv"),
    "TREC_07": os.path.join(EMAIL_DATASET_DIR, "TREC_07.csv"),
    # archive/ holds JSON, not CSV — handled separately if/when used.
}

# ---------------------------------------------------------------------------
# Model / artifact output paths
# ---------------------------------------------------------------------------
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
EMAIL_BILSTM_MODEL_PATH = os.path.join(MODELS_DIR, "email_bilstm.keras")
EMAIL_TOKENIZER_PATH = os.path.join(MODELS_DIR, "email_bilstm_tokenizer.joblib")
EMAIL_LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "email_bilstm_label_encoder.joblib")
EMAIL_TRAINING_HISTORY_PATH = os.path.join(MODELS_DIR, "email_bilstm_training_history.json")

# ---------------------------------------------------------------------------
# Evaluation / output paths
# ---------------------------------------------------------------------------
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
EMAIL_EVAL_DIR = os.path.join(OUTPUTS_DIR, "email_bilstm_evaluation")
EMAIL_EXTERNAL_VALIDATION_EVAL_DIR = os.path.join(
    OUTPUTS_DIR, "email_bilstm_external_validation"
)

# ---------------------------------------------------------------------------
# Class labels
#
# Originally spec'd as 3-way (Legitimate/Spam/Phishing), but the actual
# training data only provides a binary label (0/1) across all four
# training files — no dataset distinguishes spam from phishing. Per an
# explicit decision, this is implemented as binary classification, which
# also matches every other EMDTS modality (Website, Document, Voice are
# all binary too).
# ---------------------------------------------------------------------------
CLASS_NAMES = ["Legitimate", "Phishing"]
RAW_LABEL_MAP = {0: "Legitimate", 1: "Phishing"}

# ---------------------------------------------------------------------------
# Train / validation / test split
# ---------------------------------------------------------------------------
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # fraction of the remaining (non-test) data
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Tokenizer / sequence hyperparameters
# ---------------------------------------------------------------------------
# VOCAB_SIZE was 30000; reduced to 20000 after observing overfitting in the
# first training run (train accuracy 99.99% / loss ~0.0002 by epoch 6 while
# val_loss climbed after epoch 1). The Embedding layer (vocab_size *
# embedding_dim) accounted for ~97% of all model parameters — by far the
# dominant capacity source — so this is the single highest-leverage change
# to reduce memorization capacity relative to ~56K training examples.
VOCAB_SIZE = 20000          # max number of words kept in the vocabulary
MAX_SEQUENCE_LENGTH = 400   # sequences padded/truncated to this length
OOV_TOKEN = "<OOV>"

# ---------------------------------------------------------------------------
# BiLSTM hyperparameters
#
# Adjusted after the first training run showed clear overfitting: train
# accuracy hit 99.99% (loss ~0.0002) by epoch 6 while val_loss climbed
# every epoch after epoch 1 (0.029 -> 0.053). Changes made, each targeting
# a different source of excess capacity / lack of regularization:
#   - EMBEDDING_DIM 128 -> 100: smaller word vectors, less capacity to
#     memorize word-specific/source-specific artifacts.
#   - DROPOUT_RATE 0.4 -> 0.5: stronger regularization on the dense head.
#   - SPATIAL_DROPOUT_RATE (new): drops entire embedding dimensions at
#     random per training step, a standard NLP-specific regularizer more
#     effective on embeddings than plain per-unit Dropout.
#   - RECURRENT_DROPOUT_RATE (new): dropout on the LSTM's recurrent
#     connections. Only usable because bilstm_model.py already sets
#     use_cudnn=False (required anyway for correct masking with
#     Bidirectional — see that file), so this adds no further speed cost.
#   - L2_REG (new): weight decay on the Dense layers.
#   - EARLY_STOPPING_PATIENCE 5 -> 3: the observed val_loss curve never
#     improved after epoch 1, so patience=5 just spent 4 extra ~28-minute
#     epochs (on the T4 GPU this was trained on) before stopping, for no
#     benefit (restore_best_weights correctly used epoch 1 either way).
# These are still a starting point, not a guarantee of closing the
# external-validation generalization gap — some of that gap likely
# reflects genuine distributional differences between corpora that no
# amount of dropout fully fixes (see evaluate_external_validation.py).
# ---------------------------------------------------------------------------
EMBEDDING_DIM = 100
LSTM_UNITS = 64
DENSE_UNITS = 32
DROPOUT_RATE = 0.5
SPATIAL_DROPOUT_RATE = 0.3
RECURRENT_DROPOUT_RATE = 0.2
L2_REG = 1e-4
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
EPOCHS = 30
EARLY_STOPPING_PATIENCE = 3

MODEL_NAME_EMAIL_BILSTM = "Email BiLSTM"
