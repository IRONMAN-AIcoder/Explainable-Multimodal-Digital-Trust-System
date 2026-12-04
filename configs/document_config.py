"""
document_config.py

Central configuration for the Document Module (character-level BiLSTM
classifier over extracted document content — visible text PLUS embedded
macro source code / PDF structural keywords / HTML script contents).

Architecture decision: BiLSTM (per spec, mirroring the Email Module),
but CHARACTER-level tokenization rather than Email's word-level —
malicious document content (obfuscated VBA macros, PDF object keywords,
minified/obfuscated JS) doesn't tokenize meaningfully into "words" the
way natural-language email prose does; character-level sequences are far
more robust to that kind of adversarial obfuscation.
"""

import os

from EMDTS.configs.common_config import EMDTS_DATASET_ROOT, PROJECT_ROOT

# ---------------------------------------------------------------------------
# Dataset paths — fixed layout, one folder per format per class.
# Exact folder names confirmed against the user's actual downloaded dataset.
# ---------------------------------------------------------------------------
DOCUMENT_DATASET_DIR = os.path.join(EMDTS_DATASET_ROOT, "documents")

BENIGN_DIRS = {
    "word": os.path.join(DOCUMENT_DATASET_DIR, "Benign_Word"),
    "excel": os.path.join(DOCUMENT_DATASET_DIR, "Benign_Excel"),
    "html": os.path.join(DOCUMENT_DATASET_DIR, "Benign_HTML"),
    "pdf": os.path.join(DOCUMENT_DATASET_DIR, "Benign"),
}

MALICIOUS_DIRS = {
    "word": os.path.join(DOCUMENT_DATASET_DIR, "Malicious_Word"),
    "excel": os.path.join(DOCUMENT_DATASET_DIR, "Malicious_Excel"),
    "html": os.path.join(DOCUMENT_DATASET_DIR, "Malicious_HTML"),
    "pdf": os.path.join(DOCUMENT_DATASET_DIR, "Malicious_PDF"),
}
# NOTE: these point at each category's TOP-LEVEL folder only — the
# scanner (document/preprocessing/data_preprocessing.py's
# scan_directory) searches recursively, so it doesn't matter whether the
# actual files sit directly in this folder (e.g. the sampled dataset
# produced by sample_documents_for_upload.py) or nested one or more
# levels deeper (e.g. the raw dataset's Benign_Word/Benign_Word/ or
# Benign/Ben01/, Ben02/, ... structure) — both are found automatically.

# File extensions considered for each format when scanning a directory.
FORMAT_EXTENSIONS = {
    "word": (".docx", ".docm", ".doc"),
    "excel": (".xlsx", ".xlsm", ".xls"),
    "html": (".html", ".htm"),
    "pdf": (".pdf",),
}

# ---------------------------------------------------------------------------
# Extraction settings
# ---------------------------------------------------------------------------
# Cap on extracted characters PER FILE (before chunking) — a purely
# defensive limit against pathological files (e.g. a 500MB Excel sheet)
# ballooning extraction time; well above what any reasonable document
# needs for the model to see its actual macro/script/structural content.
MAX_EXTRACTED_CHARS_PER_FILE = 200_000

# PDF structural keywords scanned for directly in the raw file bytes
# (regex over the whole file, not just extracted page text) — these are
# the actual malicious-PDF indicators; each occurrence found is appended
# as a literal token in the extracted text so the model can learn from
# their presence/frequency, same as any other character content.
PDF_SUSPICIOUS_KEYWORDS = [
    "/JavaScript", "/JS", "/OpenAction", "/AA", "/Launch",
    "/EmbeddedFile", "/RichMedia", "/ObjStm", "/URI", "/SubmitForm",
    "/GoToE", "/GoToR",
]

EXTRACTION_MAX_WORKERS = 8  # concurrent file extraction (I/O + CPU bound)

# Default cap on files per (format, label) folder for training — keeps
# dataset size, and therefore extraction time, manageable. 0 = no cap.
# Override via train_document_bilstm.py's --max-per-category flag.
MAX_FILES_PER_CATEGORY = 2000

# ---------------------------------------------------------------------------
# Model / artifact output paths
# ---------------------------------------------------------------------------
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DOCUMENT_BILSTM_MODEL_PATH = os.path.join(MODELS_DIR, "document_bilstm.keras")
DOCUMENT_TOKENIZER_PATH = os.path.join(MODELS_DIR, "document_bilstm_tokenizer.joblib")
DOCUMENT_LABEL_ENCODER_PATH = os.path.join(
    MODELS_DIR, "document_bilstm_label_encoder.joblib"
)
DOCUMENT_TRAINING_HISTORY_PATH = os.path.join(
    MODELS_DIR, "document_bilstm_training_history.json"
)
# Cache of extracted text per file (extraction — parsing docx/xlsx/pdf/html,
# running olevba, etc. — is the slow part; cache so re-running
# preprocessing for different train/val/test splits or hyperparameters
# doesn't re-extract every file from scratch).
EXTRACTED_TEXT_CACHE_DIR = os.path.join(DOCUMENT_DATASET_DIR, "_extracted_text_cache")

# ---------------------------------------------------------------------------
# Evaluation / output paths
# ---------------------------------------------------------------------------
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
DOCUMENT_EVAL_DIR = os.path.join(OUTPUTS_DIR, "document_bilstm_evaluation")

# ---------------------------------------------------------------------------
# Class labels (binary, per spec — Safe/Malicious)
# ---------------------------------------------------------------------------
CLASS_NAMES = ["Safe", "Malicious"]
MODEL_NAME_DOCUMENT_BILSTM = "Document BiLSTM"

# ---------------------------------------------------------------------------
# Train / validation / test split
# ---------------------------------------------------------------------------
TEST_SIZE = 0.15
VAL_SIZE = 0.15
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Character-level tokenizer / sequence hyperparameters
# ---------------------------------------------------------------------------
# Character-level vocab is naturally small (every distinct byte/character
# seen, capped defensively) — nowhere near Email's 20,000 word vocab.
CHAR_VOCAB_SIZE = 300
MAX_SEQUENCE_LENGTH = 3000  # characters per chunk (see chunked inference)
OOV_TOKEN = "\x00"  # unlikely to appear in real extracted text/code

# ---------------------------------------------------------------------------
# BiLSTM hyperparameters
#
# Deliberately smaller embedding than Email's (character vocab is much
# smaller than word vocab, so less capacity is needed) but a longer
# MAX_SEQUENCE_LENGTH (characters, not words — 3000 characters is roughly
# 500-600 "words" worth of content, appropriate for macro/script text
# which is denser and less naturally segmented than prose).
# Regularization (SpatialDropout1D, recurrent dropout, L2) included from
# the start this time, rather than added after observing overfitting the
# way Email's was — applying that lesson proactively here.
# ---------------------------------------------------------------------------
EMBEDDING_DIM = 64
LSTM_UNITS = 64
DENSE_UNITS = 32
DROPOUT_RATE = 0.4
SPATIAL_DROPOUT_RATE = 0.25
RECURRENT_DROPOUT_RATE = 0.0  # MUST stay 0 for cuDNN's fused kernel to
# be usable — confirmed via TensorFlow's own documentation that
# recurrent_dropout > 0 disables the fast GPU path independent of
# masking. Document's model has no masking (unlike Email's), so with
# this at 0 there is no remaining reason to fall back to the slow
# generic kernel. SpatialDropout1D + Dense-layer Dropout + L2 still
# provide meaningful regularization without this specific mechanism.
L2_REG = 0.001
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
EPOCHS = 40
EARLY_STOPPING_PATIENCE = 5
