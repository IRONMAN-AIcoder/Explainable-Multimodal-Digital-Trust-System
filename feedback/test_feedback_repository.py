"""
test_feedback_repository.py

Exercises the Feedback Repository. Two modes:

    --haeg-json PATH
        Records ONE real case from a HAEG JSON file you already have
        — e.g. anything under EMDTS/outputs/haeg_json/, saved
        automatically every time you run llm/test_explanation_engine.py.
        Prints the new case_id so you can submit/verify feedback
        against it directly (see submit_feedback()/verify_feedback() in
        repository.py).

    --demo
        Runs a full synthetic walk through every part of the workflow
        — recording cases, submitting feedback (including one example
        of each documented weak-spot pattern), verifying it, crossing
        the per-modality retraining threshold, and similar-case
        retrieval. Doesn't need real trained models or a real API key:
        this component only ever consumes HAEG's already-stable JSON
        shape, so synthetic data in that same shape exercises the real
        logic just as validly.

Run from the parent of EMDTS/ (same convention as every other script
in this project).
"""

import argparse
import json
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _modality_l1_graph(modality, prediction, confidence, extra_nodes=None, extra_edges=None):
    root = f"{modality}_root"
    pred_id, conf_id = f"{modality}_prediction", f"{modality}_confidence"
    nodes = [
        {"node_id": root, "node_type": "modality_root", "label": modality.title(), "value": None, "modality": modality},
        {"node_id": pred_id, "node_type": "prediction", "label": f"Prediction: {prediction}", "value": prediction, "modality": modality},
        {"node_id": conf_id, "node_type": "confidence", "label": "Confidence", "value": confidence, "modality": modality},
    ] + (extra_nodes or [])
    edges = [
        {"source": pred_id, "target": root, "relationship": "generated_by", "weight": None},
        {"source": conf_id, "target": root, "relationship": "generated_by", "weight": None},
    ] + (extra_edges or [])
    return {"graph_name": f"{modality} test", "level": 1, "root_id": root, "nodes": nodes, "edges": edges}


def _make_haeg_result(modality_specs):
    """modality_specs: {modality: (prediction, confidence, extra_nodes, extra_edges)}"""
    level1 = {}
    for modality, spec in modality_specs.items():
        prediction, confidence = spec[0], spec[1]
        extra_nodes = spec[2] if len(spec) > 2 else None
        extra_edges = spec[3] if len(spec) > 3 else None
        level1[modality] = _modality_l1_graph(modality, prediction, confidence, extra_nodes, extra_edges)

    risky_labels = {"website": "Phishing", "email": "Phishing", "document": "Malicious", "voice": "Fake"}
    any_risky = any(spec[0] == risky_labels[m] for m, spec in modality_specs.items())
    overall_verdict = "Risk" if any_risky else "Trustworthy"

    level3_nodes = [{"node_id": "overall_trust_root", "node_type": "overall_trust_root", "label": "Overall Trust", "value": None, "modality": None}]
    level3_nodes.append({"node_id": "overall_prediction", "node_type": "prediction", "label": f"Overall: {overall_verdict}", "value": overall_verdict, "modality": None})

    return {
        "level1": level1,
        "level2": [],
        "level3": {"nodes": level3_nodes, "edges": []},
        "available_modalities": sorted(modality_specs.keys()),
    }


def run_demo():
    from EMDTS.feedback import repository
    from EMDTS.configs import feedback_config

    print("=== 1. Recording cases ===")

    # Case A: Website, high-confidence Phishing — matches the documented
    # saturation pattern IF later disputed toward Legitimate.
    case_a = repository.record_case(_make_haeg_result({"website": ("Phishing", 0.97)}), trust_score_result={"trust_score": 3.0})
    print(f"Case A (Website/Phishing/0.97): case_id={case_a}")

    # Case B: Document with exactly one chunk — matches the single-chunk pattern.
    doc_chunk = [{"node_id": "document_chunk_0", "node_type": "sub_evidence", "label": "Chunk 0", "value": 0.9, "modality": "document"}]
    case_b = repository.record_case(_make_haeg_result({"document": ("Malicious", 0.9, doc_chunk)}), trust_score_result={"trust_score": 10.0})
    print(f"Case B (Document/Malicious, 1 chunk): case_id={case_b}")

    # Case C: Email with a chunk dominated by 3 URL-like features — matches the link-density pattern.
    email_chunk = [{"node_id": "email_chunk_0", "node_type": "sub_evidence", "label": "Chunk 0", "value": 0.8, "modality": "email"}]
    url_features = [
        {"node_id": f"email_chunk_0_feature_{i}", "node_type": "feature", "label": url, "value": 0.3, "modality": "email"}
        for i, url in enumerate(["http://a.example.com/x", "http://b.example.com/y", "www.c.example.com/z"])
    ]
    email_edges = [{"source": "email_chunk_0", "target": f["node_id"], "relationship": "derived_from", "weight": None} for f in url_features]
    case_c = repository.record_case(
        _make_haeg_result({"email": ("Phishing", 0.75, email_chunk + url_features, email_edges)}),
        trust_score_result={"trust_score": 25.0},
    )
    print(f"Case C (Email/Phishing, 3 URL-heavy chunk features): case_id={case_c}")

    # Case D: Voice, moderate confidence — no documented weak-spot pattern applies here.
    case_d = repository.record_case(_make_haeg_result({"voice": ("Fake", 0.6)}), trust_score_result={"trust_score": 40.0})
    print(f"Case D (Voice/Fake/0.6, no weak-spot pattern): case_id={case_d}")

    print("\n=== 2. Submitting feedback (disputing each case) ===")
    fb_a = repository.submit_feedback(case_a, "website", "Legitimate", submitted_by="user1")
    print(f"Feedback on A (Website -> Legitimate): {fb_a}")
    fb_b = repository.submit_feedback(case_b, "document", "Safe", submitted_by="user1")
    print(f"Feedback on B (Document -> Safe): {fb_b}")
    fb_c = repository.submit_feedback(case_c, "email", "Legitimate", submitted_by="user1")
    print(f"Feedback on C (Email -> Legitimate): {fb_c}")
    fb_d = repository.submit_feedback(case_d, "voice", "Real", submitted_by="user1")
    print(f"Feedback on D (Voice -> Real): {fb_d}")

    assert "saturation" in fb_a["priority_reason"], "Expected Website saturation pattern to be detected"
    assert "single-chunk" in fb_b["priority_reason"], "Expected Document single-chunk pattern to be detected"
    assert "link-density" in fb_c["priority_reason"], "Expected Email link-density pattern to be detected"
    assert "matches" not in fb_d["priority_reason"], "Voice should not match any weak-spot pattern"
    print("\nConfirmed: A/B/C matched their documented weak-spot patterns (higher priority); D did not.")

    print("\n=== 3. Pending review queue, ordered by priority ===")
    for row in repository.get_pending_feedback():
        print(f"  feedback_id={row['feedback_id']:2d}  modality={row['modality']:10s}  priority={row['priority_score']:.3f}  ({row['priority_reason']})")

    print("\n=== 4. Verifying feedback and watching the retraining trigger ===")
    for fb_id in [fb_a["feedback_id"], fb_b["feedback_id"], fb_c["feedback_id"], fb_d["feedback_id"]]:
        result = repository.verify_feedback(fb_id, verified_label="(reviewer-confirmed)", verified_by="expert1")
        print(f"  Verified feedback_id={fb_id}: {result}")

    print(f"\n(Retraining threshold is {feedback_config.RETRAINING_THRESHOLD} — none of these should have triggered it yet.)")

    print("\n=== 5. Forcing the threshold to demonstrate an actual trigger (temporarily lowered to 3) ===")
    feedback_config.RETRAINING_THRESHOLD = 3
    trigger_case = repository.record_case(_make_haeg_result({"voice": ("Fake", 0.55)}), trust_score_result={"trust_score": 45.0})
    fb_ids = []
    for i in range(4):
        fb = repository.submit_feedback(trigger_case, "voice", "Real", submitted_by=f"user{i}")
        fb_ids.append(fb["feedback_id"])
    for i, fb_id in enumerate(fb_ids):
        result = repository.verify_feedback(fb_id, verified_label="Real", verified_by="expert1")
        print(f"  Verification #{i + 1}: {result}")

    print("\n=== 6. Retraining status for Voice ===")
    print(json.dumps(repository.get_retraining_status("voice"), indent=2))

    print("\n=== 7. Similar case retrieval ===")
    case_e = repository.record_case(_make_haeg_result({"website": ("Legitimate", 0.9), "email": ("Legitimate", 0.85)}), trust_score_result={"trust_score": 88.0})
    case_f = repository.record_case(_make_haeg_result({"website": ("Legitimate", 0.92), "email": ("Legitimate", 0.88)}), trust_score_result={"trust_score": 91.0})
    print(f"Recorded similar cases E (case_id={case_e}, trust=88.0) and F (case_id={case_f}, trust=91.0)")
    similar = repository.find_similar_cases(["website", "email"], "Trustworthy", overall_trust_score=88.0)
    print(f"Cases similar to E's profile (website+email, Trustworthy, ~88): {[r['case_id'] for r in similar]}")
    assert case_f in [r["case_id"] for r in similar], "Expected case F to be found as similar to case E"
    print("Confirmed: case F correctly found as similar to case E.")

    print("\n=== All demo checks passed ===")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--haeg-json", help="Path to a real haeg_json file to record as one case")
    parser.add_argument("--demo", action="store_true", help="Run the full synthetic workflow demonstration")
    args = parser.parse_args()

    if not args.haeg_json and not args.demo:
        parser.error("Provide --haeg-json PATH or --demo.")

    if args.demo:
        run_demo()
        return

    from EMDTS.feedback import repository

    with open(args.haeg_json, "r", encoding="utf-8") as f:
        haeg_result = json.load(f)
    case_id = repository.record_case(haeg_result)
    print(f"Recorded case_id={case_id} from {args.haeg_json}")
    print("Submit feedback against it with repository.submit_feedback(case_id, modality, submitted_label).")


if __name__ == "__main__":
    main()
