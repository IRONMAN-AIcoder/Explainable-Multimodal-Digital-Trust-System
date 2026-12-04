"""
website_config.py

Central configuration for the Website Module (URL Feature MLP, Screenshot
MobileNetV2, and Website Fusion).

All paths, feature ordering, and hyperparameters used across preprocessing,
training, inference, and evaluation are defined here so that every script
in the Website Module stays in sync. Do not hardcode these values anywhere
else — import them from this module instead.
"""

import os

from EMDTS.configs.common_config import EMDTS_DATASET_ROOT, PROJECT_ROOT

# ---------------------------------------------------------------------------
# Dataset root (see configs/common_config.py for EMDTS_DATASET_ROOT details)
# ---------------------------------------------------------------------------

# Exact nested layout as specified: website/phishing dataset/phishing dataset/{url,image}
_WEBSITE_PHISHING_DIR = os.path.join(
    EMDTS_DATASET_ROOT, "website", "phishing dataset", "phishing dataset"
)
DATASET_DIR = os.path.join(_WEBSITE_PHISHING_DIR, "url")
URL_FEATURES_XLSX = os.path.join(DATASET_DIR, "merged_features_final.xlsx")
# Reserved per spec for future comparison/experiments — not used in training.
DNS_FEATURE_94K_XLSX = os.path.join(DATASET_DIR, "dns_feature_94k.xlsx")

# ---------------------------------------------------------------------------
# Supplementary URL dataset — raw labeled URLs (label\turl per line, one or
# more .txt files e.g. train/val/test) added to combat the false-positive
# generalization gap found in real-world testing (the original MLP scored
# legitimate URLs like a university subdomain and a long JWT verification
# link at phishing_probability = 1.0). Unlike merged_features_final.xlsx
# (features already extracted by an external, unknown pipeline), these
# URLs are run through THIS project's own live extract_url_features()
# pipeline — the same one used at real inference time — so the resulting
# features are guaranteed consistent with how the trained model will
# actually be queried. Live DNS/WHOIS lookups are slow, so extraction
# results are cached to a CSV after first run; SUPPLEMENTARY_URL_MAX_WORKERS
# controls extraction concurrency.
# ---------------------------------------------------------------------------
SUPPLEMENTARY_URL_RAW_DIR = os.path.join(DATASET_DIR, "supplementary_urls")
SUPPLEMENTARY_URL_EXTRACTED_CSV = os.path.join(
    DATASET_DIR, "supplementary_urls_extracted.csv"
)
SUPPLEMENTARY_URL_MAX_WORKERS = 20
SUPPLEMENTARY_URL_MAX_PER_FILE = 0  # 0 = no cap, process every URL found

# ---------------------------------------------------------------------------
# Model / artifact output paths
# ---------------------------------------------------------------------------
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
WEBSITE_MLP_MODEL_PATH = os.path.join(MODELS_DIR, "website_mlp.keras")
WEBSITE_MLP_SCALER_PATH = os.path.join(MODELS_DIR, "website_mlp_scaler.joblib")
WEBSITE_MLP_LABEL_ENCODER_PATH = os.path.join(
    MODELS_DIR, "website_mlp_label_encoder.joblib"
)
WEBSITE_MLP_FEATURE_ORDER_PATH = os.path.join(
    MODELS_DIR, "website_mlp_feature_order.json"
)
WEBSITE_MLP_TRAINING_HISTORY_PATH = os.path.join(
    MODELS_DIR, "website_mlp_training_history.json"
)

# ---------------------------------------------------------------------------
# Evaluation / output paths
# ---------------------------------------------------------------------------
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
WEBSITE_MLP_EVAL_DIR = os.path.join(OUTPUTS_DIR, "website_mlp_evaluation")

# ---------------------------------------------------------------------------
# Feature ordering (CANONICAL — must never change without explicit request)
#
# This is the fixed 17-feature vector used to train and run the URL Feature
# Model (MLP). `random_domain` has been permanently removed per project spec
# (its definition was inconsistent across datasets and it could not be
# reproduced at runtime). Training and inference MUST use this exact order.
#
# Note: the module spec's architecture diagram mentions an "18-dimensional
# feature vector" — that figure predates the random_domain removal. The
# authoritative feature list (the "FINAL URL FEATURES" section of the spec)
# has 17 entries, which is what is implemented below.
# ---------------------------------------------------------------------------
FEATURE_COLUMNS = [
    # Lexical features
    "entropy",
    "url_length",
    "num_www",
    "digit_ratio_url",
    "num_subdomains",
    "hostname_length",
    "num_dots",
    "num_hyphens",
    "digit_ratio_hostname",
    "prefix_suffix",
    "num_question_marks",
    "num_equal_signs",
    # WHOIS feature
    "domain_age",
    # DNS features
    "dns_resolvable",
    "num_ip_addresses",
    "ttl",
    "num_name_servers",
]

# Column name in the source spreadsheet that holds the ground-truth label.
LABEL_COLUMN = "label"

# ---------------------------------------------------------------------------
# Raw-to-canonical column name mapping.
#
# merged_features_final.xlsx uses shorter/different column names than the
# ones implied by the spec's feature descriptions. Confirmed against the
# actual spreadsheet: it has entropy, url_length, num_www, num_subdomains,
# num_dots, num_hyphens, prefix_suffix, domain_age, dns_resolvable, ttl,
# num_name_servers, label, url, and random_domain already matching (or
# already handled); the six below are renamed to their canonical
# FEATURE_COLUMNS equivalents at load time. Update this mapping if your
# spreadsheet's column names differ further.
# ---------------------------------------------------------------------------
RAW_COLUMN_ALIASES = {
    "ratio_digits_url": "digit_ratio_url",
    "length_hostname": "hostname_length",
    "ratio_digits_host": "digit_ratio_hostname",
    "num_question_mark": "num_question_marks",
    "num_eq": "num_equal_signs",
    "num_ips": "num_ip_addresses",
}

# Human-readable class names, index-aligned with the LabelEncoder's fitted
# classes (encoder is fit at training time; this is only a display fallback).
CLASS_NAMES = ["Legitimate", "Phishing"]

# ---------------------------------------------------------------------------
# Train / validation / test split
# ---------------------------------------------------------------------------
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # fraction of the remaining (non-test) data
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# MLP hyperparameters
# ---------------------------------------------------------------------------
MLP_HIDDEN_UNITS = [64, 32, 16]
MLP_DROPOUT_RATE = 0.3
MLP_L2_REG = 0.001
MLP_LEARNING_RATE = 1e-3
MLP_BATCH_SIZE = 32
MLP_EPOCHS = 100
MLP_EARLY_STOPPING_PATIENCE = 10

# ---------------------------------------------------------------------------
# Runtime feature-extraction settings (used at inference time)
# ---------------------------------------------------------------------------
DNS_TIMEOUT_SECONDS = 5
WHOIS_TIMEOUT_SECONDS = 5
HTTP_REQUEST_TIMEOUT_SECONDS = 10

MODEL_NAME_URL_MLP = "Website URL MLP"

# ---------------------------------------------------------------------------
# Screenshot dataset paths
#
# Exact fixed layout: emdts_dataset/website/phishing dataset/phishing dataset/image/{train,val,test}
# Each split directory is expected to contain one subfolder per class
# (matching CLASS_NAMES), e.g. image/train/legitimate/*.jpg, image/train/phishing/*.jpg
# — standard tf.keras.utils.image_dataset_from_directory layout.
# ---------------------------------------------------------------------------
SCREENSHOT_DATASET_DIR = os.path.join(_WEBSITE_PHISHING_DIR, "image")
SCREENSHOT_TRAIN_DIR = os.path.join(SCREENSHOT_DATASET_DIR, "train")
SCREENSHOT_VAL_DIR = os.path.join(SCREENSHOT_DATASET_DIR, "val")
SCREENSHOT_TEST_DIR = os.path.join(SCREENSHOT_DATASET_DIR, "test")

# ---------------------------------------------------------------------------
# Screenshot model artifact paths
# ---------------------------------------------------------------------------
WEBSITE_SCREENSHOT_MODEL_PATH = os.path.join(MODELS_DIR, "mobilenetv2.keras")
WEBSITE_SCREENSHOT_LABEL_MAP_PATH = os.path.join(
    MODELS_DIR, "mobilenetv2_label_map.json"
)
WEBSITE_SCREENSHOT_TRAINING_HISTORY_PATH = os.path.join(
    MODELS_DIR, "mobilenetv2_training_history.json"
)
WEBSITE_SCREENSHOT_EVAL_DIR = os.path.join(OUTPUTS_DIR, "screenshot_model_evaluation")

# ---------------------------------------------------------------------------
# Screenshot model hyperparameters
# ---------------------------------------------------------------------------
SCREENSHOT_IMAGE_SIZE = (224, 224)  # MobileNetV2's native input size
SCREENSHOT_BATCH_SIZE = 32
SCREENSHOT_EPOCHS_HEAD = 15          # phase 1: train classification head only
SCREENSHOT_EPOCHS_FINE_TUNE = 15     # phase 2: unfreeze top layers, fine-tune
SCREENSHOT_LEARNING_RATE_HEAD = 1e-3
SCREENSHOT_LEARNING_RATE_FINE_TUNE = 1e-5
SCREENSHOT_FINE_TUNE_AT_LAYER = 100   # unfreeze from this layer index onward
SCREENSHOT_DROPOUT_RATE = 0.3
SCREENSHOT_EARLY_STOPPING_PATIENCE = 5

MODEL_NAME_SCREENSHOT = "Website Screenshot MobileNetV2"

# ---------------------------------------------------------------------------
# Screenshot capture (runtime, via headless browser)
# ---------------------------------------------------------------------------
SCREENSHOT_CAPTURE_TIMEOUT_SECONDS = 20
SCREENSHOT_PAGE_LOAD_WAIT_SECONDS = 3
SCREENSHOT_TEMP_DIR = os.path.join(PROJECT_ROOT, "outputs", "_tmp_screenshots")
SCREENSHOT_WINDOW_SIZE = (1280, 800)

# ---------------------------------------------------------------------------
# Website Fusion Module
#
# Baseline fusion is a simple confidence-weighted average (per spec: "a
# simple weighted fusion ... to establish a strong, reproducible baseline
# before considering more sophisticated fusion techniques"). Weights below
# reflect that the URL model is the PRIMARY detector and the Screenshot
# model is EXPERIMENTAL/complementary; adjust only after the ablation study
# provides evidence for a different split.
# ---------------------------------------------------------------------------
FUSION_URL_MODEL_WEIGHT = 0.55
FUSION_SCREENSHOT_MODEL_WEIGHT = 0.45
MODEL_NAME_FUSION = "Website Fusion Module"

# ---------------------------------------------------------------------------
# Fusion / ablation evaluation manifest
#
# Experiment 3 (Fusion) and the ablation study need PAIRED test samples —
# each row needs both URL features and a matching screenshot, so one fused
# prediction can be scored per sample. This pairing is not implied by the
# fixed dataset structure (merged_features_final.xlsx and image/ are
# separate, with no stated shared key), so it's expressed here as an
# explicit manifest CSV you provide once you've decided how URL rows and
# screenshots correspond in your actual data.
#
# Required manifest columns: FEATURE_COLUMNS (17 columns, same names/order
# as configs.FEATURE_COLUMNS) + "screenshot_path" (path to the matching
# image, absolute or relative to the manifest's own directory) + "label"
# (matching LABEL_COLUMN's values, e.g. "phishing"/"legitimate").
# ---------------------------------------------------------------------------
FUSION_TEST_MANIFEST_CSV = os.path.join(DATASET_DIR, "fusion_test_manifest.csv")
FUSION_EVAL_DIR = os.path.join(OUTPUTS_DIR, "fusion_evaluation")
ABLATION_EVAL_DIR = os.path.join(OUTPUTS_DIR, "ablation_study")

# ---------------------------------------------------------------------------
# Fusion manifest auto-builder (website/preprocessing/build_fusion_manifest.py)
#
# Screenshot filenames encode the source domain (e.g. "9740_www.example.com.jpg"),
# which lets the manifest be built automatically: parse domain -> reconstruct
# URL -> run the same live feature-extraction pipeline used at inference time
# (lexical + DNS + WHOIS) -> pair with the screenshot path and its
# folder-derived label. DNS/WHOIS lookups are network round-trips, so this
# is run concurrently; MANIFEST_MAX_WORKERS controls how many domains are
# looked up in parallel. MANIFEST_MAX_PER_CLASS caps how many samples per
# class are processed by default (live WHOIS lookups over an entire test
# split can take a long time) — override via the script's --max-per-class
# CLI flag to process more, or 0 for "no cap, use the full split".
# ---------------------------------------------------------------------------
MANIFEST_MAX_WORKERS = 20
MANIFEST_MAX_PER_CLASS = 150
