"""
test_explanation_engine.py

End-to-end test of Phase 6 (LLM Explanation Engine): builds a real
HAEG result from whichever modality inputs you provide (reusing
haeg/test_all_combinations.py's gather_real_outputs — no duplicated
input-gathering logic), then makes a REAL call to the Gemini API and
prints the resulting explanations.

Every run is also saved to disk, so a history builds up across runs
rather than only living in the terminal:
    EMDTS/outputs/haeg_json/haeg_<modalities>_<timestamp>.json
        The FULL HAEG result for THIS run, named by which modalities
        were actually analyzed (in a fixed website/email/document/
        voice order, regardless of the order you passed the flags in)
        plus a timestamp — e.g. haeg_email_voice_20260908_201819.json
        — so you can tell which file is which without having to open
        it and check first.
    EMDTS/outputs/explanations/explanation_log.csv
        One row appended per run — opens as a real spreadsheet in
        Excel/Google Sheets/Numbers, with each field (Trust Score,
        Website, Email, Document, Voice, Overall) in its own cell. A
        running record of every analysis you've tried.
Both are written even if the Gemini call itself fails (the graceful
fallback still produces a real result worth recording).

This is the one part of Phase 6 that could not be verified end-to-end
while building it: it needs a real GEMINI_API_KEY and network access
to Google's API, neither of which was available in the environment
this was built in. Everything upstream of the actual API call
(evidence digest formatting, retry/backoff logic, graceful fallback on
failure) was tested directly — see explanation_engine.py's docstring —
but the live call itself needs YOUR key to verify.

Setup:
    pip install google-genai pydantic
    export GEMINI_API_KEY="your-key-here"   # free key: https://aistudio.google.com/apikey

Usage (any subset of these flags — at least one required, same as
test_all_combinations.py):
    python EMDTS/llm/test_explanation_engine.py \\
        --url "https://example.com" \\
        --email-subject "Subject line here" --email-body "Body text here" \\
        --document "path/to/your/file.docx" \\
        --audio "path/to/your/file.wav"

Run from the parent of EMDTS/ (same convention as every other script
in this project).
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_EMDTS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_HAEG_JSON_DIR = os.path.join(_EMDTS_ROOT, "outputs", "haeg_json")
_EXPLANATIONS_DIR = os.path.join(_EMDTS_ROOT, "outputs", "explanations")
_EXPLANATION_LOG_PATH = os.path.join(_EXPLANATIONS_DIR, "explanation_log.csv")

# Fixed order for naming and column layout, regardless of the order
# flags were passed in on the command line — matches the same
# website/email/document/voice convention used throughout HAEG
# (level3_builder.py, llm/prompt_builder.py) so a filename or column
# position means the same thing everywhere in this project.
_MODALITY_ORDER = ["website", "email", "document", "voice"]
_TABLE_COLUMNS = ["Timestamp", "Modalities", "Model", "Trust Score", "Website", "Email", "Document", "Voice", "Overall"]


def _save_haeg_json(haeg_result: dict) -> str:
    """
    Saves the full HAEG result for this run to its own file, named by
    which modalities were actually analyzed plus a timestamp — e.g.
    haeg_email_voice_20260908_201819.json — rather than just the
    timestamp alone, so you can tell which run is which without
    opening the file first. Returns the path written.
    """
    os.makedirs(_HAEG_JSON_DIR, exist_ok=True)
    present = [m for m in _MODALITY_ORDER if m in haeg_result["available_modalities"]]
    modality_part = "_".join(present)
    # Filesystem-safe timestamp (no ":" — invalid in Windows filenames,
    # which this project runs on).
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(_HAEG_JSON_DIR, f"haeg_{modality_part}_{stamp}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(haeg_result, f, indent=2)
    return path


def _append_explanation_row(result: dict, trust_score_result: dict, available_modalities: list) -> None:
    """
    Appends one row per run to a CSV log — opens as a proper
    spreadsheet grid in Excel/Google Sheets/Numbers (each field in its
    own cell, long explanations wrap within their cell rather than
    merging into one unreadable line the way raw Markdown text does in
    a plain editor). Creates the file with a header row on the first
    run.

    Uses the csv module's own quoting rather than hand-rolled escaping
    — it correctly handles commas, quotes, and newlines inside an
    explanation automatically, which is exactly the kind of text these
    fields contain.
    """
    os.makedirs(_EXPLANATIONS_DIR, exist_ok=True)
    file_is_new = not os.path.exists(_EXPLANATION_LOG_PATH)

    row = [
        result.get("timestamp", datetime.now(timezone.utc).isoformat()),
        ", ".join(m for m in _MODALITY_ORDER if m in available_modalities),
        result.get("model", ""),
        f"{trust_score_result['trust_score']:.2f}" if trust_score_result else "",
        result.get("website_explanation") or "",
        result.get("email_explanation") or "",
        result.get("document_explanation") or "",
        result.get("voice_explanation") or "",
        result.get("overall_explanation") or "",
    ]

    # newline="" is the csv module's own documented requirement (it
    # handles line endings itself; letting Python's text layer also
    # translate them would produce blank rows on Windows). The BOM is
    # written manually, once, only when creating the file — opening in
    # "a" (append) mode with encoding="utf-8-sig" would otherwise
    # re-emit a BOM at the start of EVERY run's write, corrupting the
    # file with a stray BOM sequence in the middle each time. Excel on
    # Windows needs that BOM to reliably detect UTF-8 rather than
    # misreading non-ASCII characters using the wrong codepage.
    with open(_EXPLANATION_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        if file_is_new:
            f.write("\ufeff")
        writer = csv.writer(f)
        if file_is_new:
            writer.writerow(_TABLE_COLUMNS)
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", help="A URL to analyze with the Website module")
    parser.add_argument("--email-subject", help="Email subject line to analyze with the Email module")
    parser.add_argument("--email-body", help="Email body text to analyze with the Email module")
    parser.add_argument(
        "--email-body-file",
        help="Path to a text file containing the email body instead of --email-body — use this "
             "for real emails, since they often contain quote characters that break when pasted "
             "directly into a shell argument (PowerShell in particular treats an embedded \" as "
             "closing the string early).",
    )
    parser.add_argument("--document", help="Path to a document file (.docx/.xlsx/.html/.pdf) to analyze")
    parser.add_argument("--audio", help="Path to an audio file to analyze with the Voice module")
    parser.add_argument(
        "--show-prompt", action="store_true",
        help="Also print the exact evidence digest sent to Gemini, before the response",
    )
    args = parser.parse_args()

    if not any([args.url, args.email_subject, args.email_body, args.email_body_file, args.document, args.audio]):
        parser.error("Provide input for at least one modality — see --help for the available flags.")

    if args.email_body and args.email_body_file:
        parser.error("Provide either --email-body or --email-body-file, not both.")

    email_body = args.email_body
    if args.email_body_file:
        with open(args.email_body_file, "r", encoding="utf-8") as f:
            email_body = f.read()

    if not os.environ.get("GEMINI_API_KEY"):
        parser.error(
            "GEMINI_API_KEY environment variable is not set. Get a free key at "
            "https://aistudio.google.com/apikey and export it before running this script."
        )

    from EMDTS.haeg.haeg_pipeline import build_haeg
    from EMDTS.haeg.test_all_combinations import gather_real_outputs
    from EMDTS.llm.explanation_engine import ExplanationEngine
    from EMDTS.llm.prompt_builder import build_evidence_digest
    from EMDTS.trust_score.trust_score_generator import generate_trust_score

    outputs = gather_real_outputs(
        url=args.url, email_subject=args.email_subject, email_body=email_body,
        document_path=args.document, audio_path=args.audio,
    )
    if not outputs:
        print("None of the requested modalities produced usable output — nothing to explain.")
        sys.exit(1)

    print(f"\nAvailable modalities for this run: {list(outputs.keys())}\n", flush=True)

    haeg_result = build_haeg(
        website_output=outputs.get("website"), email_output=outputs.get("email"),
        document_output=outputs.get("document"), voice_output=outputs.get("voice"),
    )

    haeg_json_path = _save_haeg_json(haeg_result)
    print(f"Saved HAEG result to {haeg_json_path}", flush=True)

    trust_score_result = generate_trust_score(haeg_result)
    print(f"Trust score: {trust_score_result['trust_score']:.2f} / {trust_score_result['scale']:.0f}", flush=True)
    if trust_score_result["contradicting_pairs"]:
        print(f"  ({trust_score_result['contradiction_penalty_points']:.1f}-point contradiction penalty applied)", flush=True)

    if args.show_prompt:
        print("\n=== EVIDENCE DIGEST SENT TO GEMINI ===")
        print(build_evidence_digest(haeg_result, trust_score_result))
        print()

    print(f"Calling Gemini ({os.environ.get('GEMINI_MODEL', '(default model)')})...", flush=True)
    engine = ExplanationEngine()
    result = engine.explain(haeg_result, trust_score_result)

    print("\n=== EXPLANATION ENGINE RESULT ===")
    print(json.dumps(result, indent=2))

    _append_explanation_row(result, trust_score_result, haeg_result["available_modalities"])
    print(f"\nAppended this run to {_EXPLANATION_LOG_PATH}", flush=True)

    if "[unavailable]" in result["model"]:
        print(
            "\nNOTE: the live Gemini call did not succeed — see overall_explanation "
            "above for the specific error. This is the graceful-fallback path, not a crash; "
            "check your API key, network connection, and free-tier quota."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
