"""
common_config.py

Shared, module-agnostic configuration: the EMDTS project root and the
dataset root. Every module's own config file (website_config.py,
email_config.py, etc.) imports these instead of redefining them, so
there's a single source of truth for "where is EMDTS/" and "where is
emdts_dataset/".
"""

import os

# ---------------------------------------------------------------------------
# Project root — the EMDTS/ folder itself.
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# ---------------------------------------------------------------------------
# Dataset root
#
# Points at your existing `emdts_dataset/` folder (the fixed layout you
# specified). By default this is expected as a SIBLING of the EMDTS project
# folder — i.e. if EMDTS/ lives at /some/path/EMDTS, place your dataset at
# /some/path/emdts_dataset. Override with the EMDTS_DATASET_ROOT
# environment variable if you'd rather keep it somewhere else — no code
# changes needed, just set the env var before running any script:
#     export EMDTS_DATASET_ROOT=/absolute/path/to/emdts_dataset
# ---------------------------------------------------------------------------
EMDTS_DATASET_ROOT = os.path.abspath(
    os.environ.get(
        "EMDTS_DATASET_ROOT",
        os.path.join(PROJECT_ROOT, "..", "emdts_dataset"),
    )
)
