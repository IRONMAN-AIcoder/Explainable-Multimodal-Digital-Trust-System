"""
test_everything_new.py

One script exercising everything added or fixed in this session:
  - graph_schema.py's MultiDiGraph fix (a modality pair can now
    genuinely carry BOTH a contradicts/supports edge AND a
    correlated_with edge, instead of the second silently erasing the
    first)
  - visualize_graph.py's matching rendering fix, plus distinct edge
    curvature so both relationship types draw as visually separate
    arcs when a pair has both
  - Feedback Repository (Phase 7): recording this case, disputing
    every present modality's own prediction, verifying it, checking
    each modality's independent retraining-trigger status, and
    similar-case retrieval
  - test_explanation_engine.py's modality-based haeg_json naming and
    the Trust-Score-inclusive CSV log (only reached if GEMINI_API_KEY
    is set — the one piece here that needs a real key/network call;
    everything above it runs regardless)

HOW TO USE: fill in the fields in the EDIT THESE section below, then
run (from inside your EMDTS folder, same as your other scripts):
    python test_everything_new.py
No command-line flags to fight with — paste your test inputs directly
into the variables, which is also why EMAIL_BODY below is a plain
triple-quoted string: paste a real email with commas/quotes/line
breaks straight in, no PowerShell escaping needed.

Leave any field as "" to skip that modality. At least one must be filled in.
"""

import json
import os
import shutil
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# This script's own Step 8 verifies every modality automatically with a
# placeholder label, purely to prove the dispute -> verify -> file ->
# threshold-check mechanism works end-to-end without needing a real
# reviewer available. That placeholder-labeled output must never land
# in the SAME folders real, human-reviewed cases get filed into (see
# feedback/submit_dispute.py + feedback/review_pending_feedback.py for
# the real workflow) — confirmed as a real, live problem: without this
# isolation, running this script even once mixes a fake "test
# verification" label into the same document/ folder your actual
# verified labels go into. Kept entirely separate here instead.
_TEST_DEMO_RETRAINING_DIR = os.path.join(_PROJECT_ROOT, "EMDTS", "outputs", "retraining_data_TEST_DEMO")

# ============================ EDIT THESE ============================

URL = "https://vynam.com/system/engine/modl/index.htm"
EMAIL_SUBJECT = ""  # e.g. "Replica Watches"

EMAIL_BODY = """

""".strip()  # paste a real email body directly between the triple quotes — no escaping needed

EMAIL_BODY_FILE = ""  # OR a path to a .txt file instead — leave EMAIL_BODY empty if you use this

DOCUMENT_PATH = ""

AUDIO_PATH = ""

# ======================================================================

OPPOSITE_LABEL = {
    "website": {"Phishing": "Legitimate", "Legitimate": "Phishing"},
    "email": {"Phishing": "Legitimate", "Legitimate": "Phishing"},
    "document": {"Malicious": "Safe", "Safe": "Malicious"},
    "voice": {"Fake": "Real", "Real": "Fake"},
}


def _header(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def main():
    if EMAIL_BODY_FILE and EMAIL_BODY:
        print("Set only one of EMAIL_BODY or EMAIL_BODY_FILE, not both.")
        sys.exit(1)
    email_body = EMAIL_BODY or None
    if EMAIL_BODY_FILE:
        with open(EMAIL_BODY_FILE, "r", encoding="utf-8") as f:
            email_body = f.read()

    if not any([URL, EMAIL_SUBJECT, email_body, DOCUMENT_PATH, AUDIO_PATH]):
        print("Fill in at least one field in the EDIT THESE section at the top of this file.")
        sys.exit(1)

    from EMDTS.haeg.haeg_pipeline import build_haeg
    from EMDTS.haeg.test_all_combinations import gather_real_outputs
    from EMDTS.haeg.visualize_graph import draw_graph
    from EMDTS.trust_score.trust_score_generator import generate_trust_score
    from EMDTS.feedback import repository as fb

    _header("STEP 1 — Gathering real predictions")
    outputs = gather_real_outputs(
        url=URL or None, email_subject=EMAIL_SUBJECT or None, email_body=email_body,
        document_path=DOCUMENT_PATH or None, audio_path=AUDIO_PATH or None,
        keep_website_screenshot=bool(URL),  # only matters when Website is actually being analyzed
    )
    if not outputs:
        print("None of the provided inputs produced usable output.")
        sys.exit(1)
    print(f"Available modalities: {list(outputs.keys())}")

    haeg_result = build_haeg(
        website_output=outputs.get("website"), email_output=outputs.get("email"),
        document_output=outputs.get("document"), voice_output=outputs.get("voice"),
    )

    _header("STEP 2 — Trust Score Generator")
    trust_score_result = generate_trust_score(haeg_result)
    print(json.dumps(trust_score_result, indent=2))
    if trust_score_result["contradicting_pairs"]:
        print("\n>>> Contradiction penalty applied for:")
        for pair in trust_score_result["contradicting_pairs"]:
            print(f"    {pair['modality_a']} vs {pair['modality_b']} (weight={pair['weight']}, penalty={pair['penalty_points']})")

    _header("STEP 3 — Rendering graphs (verifies the MultiDiGraph fix)")
    out_dir = os.path.join(_PROJECT_ROOT, "EMDTS", "outputs", "haeg_visualizations")
    os.makedirs(out_dir, exist_ok=True)
    for modality, graph_dict in haeg_result["level1"].items():
        path = os.path.join(out_dir, f"test_level1_{modality}.png")
        draw_graph(graph_dict, f"{modality.title()} - Level 1", path)
        print(f"  Saved {path}")
    level3_path = os.path.join(out_dir, "test_level3_combined.png")
    draw_graph(haeg_result["level3"], "Level 3 - Combined", level3_path)
    print(f"  Saved {level3_path}")

    # Check for a genuine dual-edge case directly from the real edges —
    # not just trust_score_result["contradicting_pairs"], which only
    # covers contradicts. A pair can ALSO carry both a supports edge
    # AND a correlated_with edge at once (same underlying rule as
    # contradicts+correlated_with), which contradicting_pairs alone
    # would miss entirely.
    lateral_relationships = {"supports", "contradicts", "correlated_with"}
    relationships_per_pair = {}
    for edge in haeg_result["level3"]["edges"]:
        if edge["relationship"] in lateral_relationships:
            pair_key = frozenset([edge["source"], edge["target"]])
            relationships_per_pair.setdefault(pair_key, set()).add(edge["relationship"])
    has_dual_edge = any(len(rels) >= 2 for rels in relationships_per_pair.values())

    if has_dual_edge:
        print(
            "  >>> Open the Level 3 PNG — at least one modality pair in this run has TWO "
            "relationship types between them (e.g. Supports/Contradicts AND Correlated With), "
            "curved apart from each other — that's today's rendering fix showing up."
        )
    else:
        print(
            "  (No modality pair in this run has more than one relationship type between "
            "them, so the dual-edge fix has nothing to show visually here — that's fine, it "
            "just means no two of these modalities both agreed/disagreed AND had similar "
            "confidence levels.)"
        )

    _header("STEP 4 — Saving HAEG JSON with modality-based naming")
    from EMDTS.llm.test_explanation_engine import _save_haeg_json
    haeg_json_path = _save_haeg_json(haeg_result)
    print(f"  Saved {haeg_json_path}")

    _header("STEP 5 — Feedback Repository: recording this case")
    website_screenshot_path = outputs.get("website", {}).get("screenshot_path")
    case_id = fb.record_case(
        haeg_result, trust_score_result=trust_score_result,
        website_url=URL or None, email_subject=EMAIL_SUBJECT or None, email_body=email_body,
        document_path=DOCUMENT_PATH or None, audio_path=AUDIO_PATH or None,
        website_screenshot_path=website_screenshot_path,
    )
    print(f"  case_id = {case_id}")
    if website_screenshot_path:
        # record_case() has now made its OWN copy — this original
        # temp file is this script's responsibility to clean up,
        # per ScreenshotModelPredictor.predict()'s own docstring.
        from EMDTS.website.preprocessing.screenshot_capture import delete_screenshot
        delete_screenshot(website_screenshot_path)

    _header("STEP 6 — Feedback Repository: disputing every present modality's prediction")
    feedback_ids = []
    for modality in haeg_result["available_modalities"]:
        original = outputs[modality]["prediction"]
        disputed_label = OPPOSITE_LABEL[modality].get(original, original)
        fb_result = fb.submit_feedback(case_id, modality, disputed_label, submitted_by="test_everything_new")
        feedback_ids.append((modality, fb_result["feedback_id"]))
        print(f"  {modality}: disputed '{original}' -> '{disputed_label}'  |  priority={fb_result['priority_score']}  |  {fb_result['priority_reason']}")

    _header("STEP 7 — Pending review queue (highest priority first)")
    for row in fb.get_pending_feedback():
        print(f"  feedback_id={row['feedback_id']}  modality={row['modality']:9s}  priority={row['priority_score']:.3f}  ({row['priority_reason']})")

    _header("STEP 8 — Verifying each piece of feedback, checking retraining status")
    print(f"  (Demo verification only — filed to an isolated test directory, NOT your real")
    print(f"   retraining_data folder: {_TEST_DEMO_RETRAINING_DIR})")
    for modality, feedback_id in feedback_ids:
        result = fb.verify_feedback(
            feedback_id, verified_label="(test verification)", verified_by="test_everything_new",
            retraining_data_dir=_TEST_DEMO_RETRAINING_DIR,
        )
        print(f"  Verified {modality} feedback_id={feedback_id}: {result}")
        if result["filed_to"]:
            print(f"    -> filed for retraining at: {result['filed_to']}")
    for modality in haeg_result["available_modalities"]:
        print(f"  Retraining status ({modality}): {fb.get_retraining_status(modality)}")

    # The demo's own throwaway files served their entire purpose the
    # moment the "filed for retraining at: ..." lines above confirmed
    # each write worked — nothing here is ever meant to be kept, so
    # there is no reason to let this folder grow by one more case every
    # single time this script runs. Clean it up now rather than leaving
    # that for later.
    if os.path.isdir(_TEST_DEMO_RETRAINING_DIR):
        shutil.rmtree(_TEST_DEMO_RETRAINING_DIR)
        print(f"  Cleaned up the demo's own throwaway files at {_TEST_DEMO_RETRAINING_DIR} (already confirmed above).")

    _header("STEP 8b — Exporting verified feedback in retraining-ready shape")
    for modality in haeg_result["available_modalities"]:
        export = fb.export_verified_feedback_for_retraining(modality, only_uncounted=False)
        print(f"  {modality}: {len(export)} (raw input, verified label) pair(s) ready to retrain on")
        for entry in export[-1:]:  # just show the most recent, full history can get long
            print(f"    most recent: input={entry['input']}, verified_label={entry['verified_label']!r}")

    _header("STEP 9 — Similar case retrieval")
    overall_verdict = next(
        n["value"] for n in haeg_result["level3"]["nodes"] if n["modality"] is None and n["node_type"] == "prediction"
    )
    similar = fb.find_similar_cases(haeg_result["available_modalities"], overall_verdict, overall_trust_score=trust_score_result["trust_score"])
    print(f"  Cases similar to this one (excluding itself, may be empty on a first run): {[r['case_id'] for r in similar]}")

    _header("STEP 10 — LLM Explanation Engine (only if GEMINI_API_KEY is set)")
    if os.environ.get("GEMINI_API_KEY"):
        from EMDTS.llm.explanation_engine import ExplanationEngine
        from EMDTS.llm.test_explanation_engine import _append_explanation_row, _EXPLANATION_LOG_PATH
        engine = ExplanationEngine()
        explanation_result = engine.explain(haeg_result, trust_score_result)
        print(json.dumps(explanation_result, indent=2))
        _append_explanation_row(explanation_result, trust_score_result, haeg_result["available_modalities"])
        print(f"  Appended to {_EXPLANATION_LOG_PATH} (now includes the Trust Score column)")
    else:
        print("  GEMINI_API_KEY not set — skipping the live LLM call. Everything above still ran and is valid.")

    _header("DONE")


if __name__ == "__main__":
    main()
