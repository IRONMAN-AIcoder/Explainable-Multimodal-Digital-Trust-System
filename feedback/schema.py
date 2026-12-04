"""
feedback/schema.py

SQLite schema for the Feedback Repository. Four tables, each mapping
directly to one thing the spec asks this component to remember:

    cases                - one row per full HAEG analysis run: the
                            HAEG graph, trust score, and LLM
                            explanation, all as their own JSON blobs
                            (each already a plain JSON-serializable
                            dict elsewhere in this project — this
                            table doesn't reshape them, just stores
                            them), plus a few columns pulled out for
                            fast querying (available_modalities,
                            overall_verdict, overall_trust_score).
                            ALSO stores the actual raw input that was
                            analyzed — website_url, email_subject/
                            email_body as plain text, and document_path/
                            audio_path pointing at a COPY of the
                            original file kept in
                            configs.feedback_config.RAW_INPUTS_DIR (not
                            the caller's original path, which might be
                            a temp file gone long before this case is
                            ever pulled for retraining). Without this,
                            the repository could tell you a prediction
                            was disputed and later verified, but not
                            hand back anything usable to actually
                            retrain on — derived evidence (features,
                            occlusion words, MFCC values) isn't the
                            same thing as the input itself. See
                            repository.py's export_verified_feedback_
                            for_retraining(). Also stores
                            extracted_from_case_id (nullable) — set
                            when this case exists because a document
                            embedded inside ANOTHER case's document was
                            extracted and analyzed as its own
                            independent case (see artifact_extraction/
                            process_embedded_documents.py), rather than
                            expanding "one artifact per modality per
                            case" to somehow hold two documents in one
                            case. Without this, the link between the
                            two cases would be lost entirely — a
                            reviewer looking at the embedded document's
                            case later would have no way to know it
                            came from somewhere else.
    modality_predictions - one row per modality's prediction WITHIN a
                            case — lets a piece of feedback point at
                            exactly which modality's call it disputes,
                            and lets the retraining trigger count
                            disputes per modality independently.
    feedback             - one row per submitted dispute: what was
                            submitted, its priority score for the
                            human-review queue, and — once a reviewer
                            acts on it — the verified correct label.
                            Never counts toward retraining until
                            verified=1.
    retraining_events     - one row per time a modality's verified,
                            not-yet-consumed feedback crossed
                            RETRAINING_THRESHOLD — a durable log of
                            when continual learning was signalled,
                            not a record of the retraining itself
                            (that's each module's own training/
                            pipeline, already built in earlier phases;
                            this repository's job is to detect and
                            signal the trigger, not to own retraining
                            code for four different model
                            architectures).

Plain sqlite3 (standard library), no ORM — consistent with this
project's pattern of not adding a dependency until there's a concrete
reason to (matching, e.g., configs/llm_config.py choosing a direct
API client over a heavier framework).
"""

import sqlite3
from contextlib import contextmanager

from EMDTS.configs import feedback_config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    available_modalities TEXT NOT NULL,
    overall_verdict TEXT,
    overall_trust_score REAL,
    haeg_json TEXT NOT NULL,
    trust_score_json TEXT,
    explanation_json TEXT,
    website_url TEXT,
    email_subject TEXT,
    email_body TEXT,
    document_path TEXT,
    audio_path TEXT,
    website_screenshot_path TEXT,
    extracted_from_case_id INTEGER
);

CREATE TABLE IF NOT EXISTS modality_predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id INTEGER NOT NULL REFERENCES cases(case_id),
    modality TEXT NOT NULL,
    prediction TEXT NOT NULL,
    confidence REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id INTEGER NOT NULL REFERENCES cases(case_id),
    modality TEXT NOT NULL,
    submitted_label TEXT NOT NULL,
    submitted_by TEXT,
    submitted_at TEXT NOT NULL,
    priority_score REAL NOT NULL,
    priority_reason TEXT NOT NULL,
    verified INTEGER NOT NULL DEFAULT 0,
    verified_label TEXT,
    verified_by TEXT,
    verified_at TEXT,
    counted_toward_retraining INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS retraining_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    modality TEXT NOT NULL,
    triggered_at TEXT NOT NULL,
    verified_feedback_count INTEGER NOT NULL,
    threshold_used INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_case ON modality_predictions(case_id);
CREATE INDEX IF NOT EXISTS idx_feedback_modality_verified ON feedback(modality, verified, counted_toward_retraining);
CREATE INDEX IF NOT EXISTS idx_cases_lookup ON cases(available_modalities, overall_verdict);
"""

# Columns added to `cases` after this table first shipped (raw-input
# storage — see repository.py's record_case()). CREATE TABLE IF NOT
# EXISTS, above, only runs for a database that doesn't exist yet; it
# does nothing for a database that already has an OLDER `cases` table
# without these columns — confirmed directly: record_case() against a
# pre-upgrade database fails with "table cases has no column named
# website_url" rather than silently working. _migrate_schema() below
# adds any columns an existing database is missing, so a database
# created before this feature existed keeps all its history instead of
# needing to be deleted and started over.
_CASES_COLUMNS_ADDED_LATER = [
    "website_url", "email_subject", "email_body", "document_path", "audio_path",
    "website_screenshot_path", "extracted_from_case_id",
]


def _migrate_schema(conn: sqlite3.Connection) -> None:
    existing_columns = {row[1] for row in conn.execute("PRAGMA table_info(cases)").fetchall()}
    for column in _CASES_COLUMNS_ADDED_LATER:
        if column not in existing_columns:
            conn.execute(f"ALTER TABLE cases ADD COLUMN {column} TEXT")


@contextmanager
def get_connection():
    """
    Yields a sqlite3 connection with row access by column name
    (sqlite3.Row) and the schema already ensured to exist — every
    caller can just use this without a separate "did I initialize the
    DB yet" step. Commits on clean exit, rolls back on exception,
    always closes.
    """
    conn = sqlite3.connect(feedback_config.DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.executescript(_SCHEMA)
        _migrate_schema(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
