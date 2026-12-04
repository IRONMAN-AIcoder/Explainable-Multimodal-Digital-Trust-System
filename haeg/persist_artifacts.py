"""
haeg/persist_artifacts.py

Wires HAEG JSON logging, PNG graph visualization, and the explanation
CSV log into the LIVE pipeline. Before this, all three only ever ran
from pre-webapp test scripts (llm/test_explanation_engine.py's
_save_haeg_json/_append_explanation_row, haeg/test_all_combinations.py
and haeg/test_everything_new.py's draw_graph calls) — main.py's
analyze(), the one real orchestrated entry point, never called any of
them, so a real case's full audit trail only ever lived in the
Feedback Repository's database columns, not as browsable files under
outputs/. Explicitly parked earlier ("leave this if I need it I'll
ask it later") — this wires it in, on request.

Reuses haeg/visualize_graph.py's draw_graph() completely unchanged.
The JSON/CSV logic below is the same shape as the test-script
originals in llm/test_explanation_engine.py, adapted to key everything
by case_id instead of a timestamp+modality-list — case_id is the more
useful, authoritative identifier now that every real case actually has
one (the test scripts predate record_case() existing), and matches
this project's own established "case_<id>"-keyed file-naming
convention (see feedback/repository.py's _copy_raw_input).

Deliberately resilient, not required-to-succeed: every write here is
independently wrapped so a permissions error, a full disk, or a
matplotlib failure prints a warning and moves on rather than losing
the real analysis result the caller already has in hand — this is
audit/diagnostic tooling on top of a result that's already been
computed and recorded, not a step the pipeline depends on to produce
that result. Matches this project's project-wide "system should never
crash" requirement, applied here to a component that's pure add-on.
"""

import csv
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

_EMDTS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_HAEG_JSON_DIR = os.path.join(_EMDTS_ROOT, "outputs", "haeg_json")
_HAEG_VIZ_DIR = os.path.join(_EMDTS_ROOT, "outputs", "haeg_visualizations")
_EXPLANATIONS_DIR = os.path.join(_EMDTS_ROOT, "outputs", "explanations")
_EXPLANATION_LOG_PATH = os.path.join(_EXPLANATIONS_DIR, "explanation_log.csv")

# Same fixed display/column order used throughout HAEG and the LLM
# Explanation Engine (level3_builder.py, llm/prompt_builder.py,
# llm/test_explanation_engine.py) so a column position or filename
# segment means the same thing everywhere in this project.
_MODALITY_ORDER = ["website", "email", "document", "voice"]
_TABLE_COLUMNS = [
    "Case ID", "Timestamp", "Modalities", "Model",
    "Trust Score", "Website", "Email", "Document", "Voice", "Overall",
]


def _warn(case_id: int, what: str, error: Exception) -> None:
    """Never lets a persistence failure propagate to the caller — see
    this module's own docstring on why. Printed, not raised."""
    print(
        f"WARNING: could not save {what} for case_id={case_id} "
        f"({type(error).__name__}: {error}) — the analysis result itself is unaffected.",
        file=sys.stderr,
    )


def _save_haeg_json(case_id: int, haeg_result: Dict[str, Any]) -> Optional[str]:
    """Saves the full HAEG result to outputs/haeg_json/case_<id>.json.
    Returns the path written, or None if the write failed."""
    try:
        os.makedirs(_HAEG_JSON_DIR, exist_ok=True)
        path = os.path.join(_HAEG_JSON_DIR, f"case_{case_id}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(haeg_result, f, indent=2)
        return path
    except Exception as e:
        _warn(case_id, "HAEG JSON", e)
        return None


def _save_visualizations(case_id: int, haeg_result: Dict[str, Any]) -> List[str]:
    """
    Renders one Level 1 PNG per available modality plus one Level 3
    PNG for this case's actual combination, to
    outputs/haeg_visualizations/case_<id>/ — the same per-graph
    rendering haeg/test_everything_new.py's STEP 3 already does for a
    single real run, just relocated under a case-keyed subfolder
    instead of a flat "test_..." filename, since a live system
    accumulates many cases where the test script only ever handled
    one at a time.

    Returns the list of paths actually written (partial lists are
    possible — one modality's PNG failing to render doesn't stop the
    others, or the Level 3 one, from being attempted).
    """
    written: List[str] = []
    try:
        from EMDTS.haeg.visualize_graph import draw_graph
    except Exception as e:
        _warn(case_id, "visualizations (visualize_graph import failed)", e)
        return written

    case_dir = os.path.join(_HAEG_VIZ_DIR, f"case_{case_id}")

    for modality, level1_graph_dict in haeg_result.get("level1", {}).items():
        try:
            os.makedirs(case_dir, exist_ok=True)
            path = os.path.join(case_dir, f"{modality}_level1.png")
            draw_graph(level1_graph_dict, f"Case #{case_id} — {modality.title()} Level 1 Evidence Graph", path)
            written.append(path)
        except Exception as e:
            _warn(case_id, f"{modality} Level 1 visualization", e)

    level3_graph_dict = haeg_result.get("level3")
    if level3_graph_dict is not None:
        try:
            os.makedirs(case_dir, exist_ok=True)
            path = os.path.join(case_dir, "level3.png")
            modalities_label = "+".join(m.title() for m in haeg_result.get("available_modalities", []))
            draw_graph(level3_graph_dict, f"Case #{case_id} — Level 3 Unified Trust Graph ({modalities_label})", path)
            written.append(path)
        except Exception as e:
            _warn(case_id, "Level 3 visualization", e)

    return written


def _append_explanation_row(
    case_id: int,
    explanation_result: Optional[Dict[str, Any]],
    trust_score_result: Optional[Dict[str, Any]],
    available_modalities: List[str],
) -> bool:
    """
    Appends one row per case to outputs/explanations/explanation_log.csv
    — same shape/quoting/BOM handling as
    llm/test_explanation_engine.py's own _append_explanation_row, plus
    a leading Case ID column (the test-script version predates
    case_id existing).

    No-ops (nothing to log, returns False) when explanation_result is
    None — e.g. GEMINI_API_KEY wasn't set for this run, or the LLM
    call was skipped — since a row of blank explanation cells isn't a
    useful audit entry; the HAEG JSON and visualizations are still
    saved for that case regardless (see save_haeg_artifacts below),
    only this CSV row is conditional.
    """
    if explanation_result is None:
        return False
    try:
        os.makedirs(_EXPLANATIONS_DIR, exist_ok=True)
        file_is_new = not os.path.exists(_EXPLANATION_LOG_PATH)

        row = [
            case_id,
            explanation_result.get("timestamp", datetime.now(timezone.utc).isoformat()),
            ", ".join(m for m in _MODALITY_ORDER if m in available_modalities),
            explanation_result.get("model", ""),
            f"{trust_score_result['trust_score']:.2f}" if trust_score_result else "",
            explanation_result.get("website_explanation") or "",
            explanation_result.get("email_explanation") or "",
            explanation_result.get("document_explanation") or "",
            explanation_result.get("voice_explanation") or "",
            explanation_result.get("overall_explanation") or "",
        ]

        # Same newline="" / manual-BOM-on-create-only handling as
        # llm/test_explanation_engine.py's own version — see that
        # file's docstring for why (Windows line-ending correctness,
        # avoiding a re-emitted BOM corrupting every appended row).
        with open(_EXPLANATION_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            if file_is_new:
                f.write("\ufeff")
            writer = csv.writer(f)
            if file_is_new:
                writer.writerow(_TABLE_COLUMNS)
            writer.writerow(row)
        return True
    except Exception as e:
        _warn(case_id, "explanation log row", e)
        return False


def save_haeg_artifacts(
    case_id: int,
    haeg_result: Dict[str, Any],
    trust_score_result: Optional[Dict[str, Any]] = None,
    explanation_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Public entry point — call this right after record_case() returns a
    case_id. main.py's analyze() calls this for the primary case, and
    artifact_extraction/process_embedded_documents.py's shared
    _process_embedded_items() calls it for every linked case too, so
    every real case gets the same three artifacts, not just the
    primary one.

    Writes:
      - outputs/haeg_json/case_<id>.json            (full HAEG result)
      - outputs/haeg_visualizations/case_<id>/*.png (Level 1 per modality + Level 3)
      - outputs/explanations/explanation_log.csv    (one appended row, only when explanation_result is given)

    Every write is independently wrapped (see this module's own
    docstring) — a failure in one never blocks the others, and nothing
    here ever raises back to the caller.

    Returns:
        {
            "haeg_json_path": str or None,
            "visualization_paths": [str, ...],   # may be a partial list
            "logged_explanation": bool,
        }
        Purely informational — nothing in this pipeline depends on
        reading this return value; it's there for a caller (or a
        future test) that wants to confirm what actually got written.
    """
    haeg_json_path = _save_haeg_json(case_id, haeg_result)
    visualization_paths = _save_visualizations(case_id, haeg_result)
    logged_explanation = _append_explanation_row(
        case_id, explanation_result, trust_score_result, haeg_result.get("available_modalities", [])
    )

    return {
        "haeg_json_path": haeg_json_path,
        "visualization_paths": visualization_paths,
        "logged_explanation": logged_explanation,
    }
