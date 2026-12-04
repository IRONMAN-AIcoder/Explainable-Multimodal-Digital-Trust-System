"""
configs/feedback_config.py

Configuration for Phase 7 (Feedback Repository) — storage location,
the per-modality continual-learning retraining threshold, and the
constants behind the human-review priority queue.

Storage: SQLite, not a hosted database. Every other component in this
project is file-based (each module's own .keras/.pkl files, HAEG's
JSON dumps, the CSV explanation log) — SQLite fits that exact pattern:
zero setup, in Python's standard library, one portable file, no
network dependency. A hosted/server database was considered and
explicitly not chosen: this repository is meant to be foundational,
always-on infrastructure (every future explanation is supposed to be
able to draw on historical case retrieval from it), so making it
depend on a live connection to a third-party service would be a larger
single point of failure than anything else in the system — the
opposite of every other network-dependent piece here (the LLM
Explanation Engine, Website's DNS/WHOIS/screenshot lookups), which are
all treated as *optional*, gracefully-degradable calls, never as the
system's own memory.

Verification: feedback is stored the moment it's submitted, but never
counts toward retraining until a human reviewer explicitly verifies
it — see repository.py. This isn't a stand-in for automation; it's a
scoped decision: an LLM/agent judging whether a disputed prediction is
actually correct would be doing real classification, which is exactly
the thing this project has drawn a hard line against everywhere else
(HAEG "does not classify or modify predictions"; the LLM Explanation
Engine "never predicts"). What IS automated is triage — deciding which
disputes a human should look at FIRST, not deciding truth. See
PRIORITY_* below and repository.py's _score_priority().
"""

import os

# --- Storage ---
DB_PATH = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "outputs", "feedback_repository.db"))

# --- Continual learning trigger ---
# Per-modality, independent — Website/Email/Document/Voice will each
# accumulate disputed, human-verified feedback at different rates, so
# each gets its own counter and its own crossing of this threshold.
# A starting value, not a derived one — same status as
# level2_builder.py's CONFIDENCE_CORRELATION_THRESHOLD and
# trust_score_config.py's MAX_CONTRADICTION_PENALTY_POINTS: reasonable
# to start with, easy to revisit once real feedback volume exists to
# reason about.
RETRAINING_THRESHOLD = 50

# --- Human-review priority queue ---
# priority_score = (1 - original_confidence) + (KNOWN_WEAK_SPOT_BONUS if matched)
# Purely a RELATIVE ordering for a reviewer's queue, not a probability
# — higher means "look at this one sooner", nothing more.
#
# The confidence term alone already does most of the real work: a
# disputed prediction the model was barely sure about (low confidence)
# is inherently more worth a second look than one it was very
# confident about. The bonus adds one further, specific signal: cases
# that match a pattern this project has already found and documented
# through real testing, in earlier phases, get bumped up. Each pattern
# below is cited to where it was actually found, not invented for this
# component.
KNOWN_WEAK_SPOT_PRIORITY_BONUS = 0.3

# How many similar historical cases to surface by default when HAEG
# asks the repository for related past cases (per spec's "historical
# case retrieval" requirement).
DEFAULT_SIMILAR_CASE_LIMIT = 5
DEFAULT_TRUST_SCORE_TOLERANCE = 10.0  # points, on the 0-100 scale

# Where raw input files (document/audio) get COPIED to when a case is
# recorded with them — not referenced by their original path, which
# might be a temp file or might get moved/deleted long before a case
# is ever pulled for retraining. URL/email text is small enough to
# just live directly in the cases table instead (see schema.py).
RAW_INPUTS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "outputs", "feedback_raw_inputs"))

# Where a case's raw input gets FILED once a human verifies its correct
# label — organized to match how this project's real training datasets
# are actually structured, not just the database's own convenient
# shape, so it can be merged into the existing dataset with minimal
# extra work:
#   website/features.csv     one row per case (feature columns match
#                             the URL model's own training data exactly
#                             — see repository.py's
#                             _website_feature_label_to_key())
#   website/screenshots/     screenshot images, when available (see
#                             the note in repository.py — currently
#                             never populated, since the Website module
#                             deletes captured screenshots immediately
#                             after inference and never persists one
#                             anywhere this could read from)
#   email/dataset.csv        one row per case (subject, body, label)
#   document/<label>/        raw file copies, one subfolder per label —
#   voice/<label>/           matches the real datasets' own folder-per-
#                             class convention exactly (confirmed:
#                             Malicious_HTML/Benign_HTML,
#                             voice/.../real/, voice/.../fake/)
# This is DELIBERATELY separate from the RAW_INPUTS_DIR staging copy
# above — that copy exists the moment a case is recorded, before
# anyone has disputed or verified anything; this one only ever
# receives a case after a human has confirmed its correct label.
RETRAINING_DATA_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "outputs", "retraining_data"))
