"""
review_pending_feedback.py

The actual human-review workflow for the Feedback Repository: walks
through every pending (unverified) dispute, highest priority first,
shows you enough real context to make an informed judgment call, and
asks YOU to type the correct label. That typed label is what
verify_feedback() records and what actually gets filed for retraining
(see repository.py) — nothing here guesses or auto-fills a label.

This is a different thing from test_everything_new.py's own
verification step: that script exists to prove the MECHANISM works
end-to-end on every run without needing a person available, so it
deliberately writes a placeholder label ("(test verification)")
instead of asking anything. A placeholder is fine for testing the
pipeline; it is obviously not something you'd ever want a real model
retrained on. This script is where real review actually happens.

Usage:
    python EMDTS/feedback/review_pending_feedback.py
    python EMDTS/feedback/review_pending_feedback.py --modality document
    python EMDTS/feedback/review_pending_feedback.py --reviewer "your name"

At each item: type the correct label and press Enter to verify it,
's' to skip it for now (it stays pending), or 'q' to stop reviewing.

Run from the parent of EMDTS/ (same convention as every other script
in this project).
"""

import argparse
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _print_case_context(case: dict, modality: str) -> None:
    """Prints whatever raw input and explanation is actually available
    for this case's disputed modality — enough to make a real judgment
    call, not just a bare label to rubber-stamp."""
    trust_line = ""
    if case["overall_trust_score"] is not None:
        trust_line = f"  (trust score {case['overall_trust_score']:.2f}/100)"
    print(f"  Case #{case['case_id']} — recorded {case['created_at']}")
    print(f"  Overall verdict: {case['overall_verdict']}{trust_line}")

    if modality == "website" and case["website_url"]:
        print(f"  URL: {case['website_url']}")
        if case["website_screenshot_path"] and os.path.exists(case["website_screenshot_path"]):
            print(f"  Screenshot: {case['website_screenshot_path']}  (open this to look at it)")
    elif modality == "email" and (case["email_subject"] or case["email_body"]):
        print(f"  Subject: {case['email_subject']}")
        print(f"  Body: {case['email_body']}")
    elif modality == "document" and case["document_path"]:
        print(f"  Document file: {case['document_path']}  (open this to review it)")
    elif modality == "voice" and case["audio_path"]:
        print(f"  Audio file: {case['audio_path']}  (play this to review it)")
    else:
        print("  (no raw input was stored for this case — review from the explanation below only)")

    explanation = case.get("explanation_json")
    if explanation:
        key = f"{modality}_explanation"
        if explanation.get(key):
            print(f"  LLM's explanation for this modality: {explanation[key]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modality", choices=["website", "email", "document", "voice"], help="Only review this modality's queue")
    parser.add_argument("--reviewer", default=None, help="Your name/identifier, recorded as verified_by. Asked interactively if omitted.")
    args = parser.parse_args()

    from EMDTS.feedback import repository as fb

    reviewer = args.reviewer or input("Reviewer name/ID: ").strip()
    if not reviewer:
        print("A reviewer name is required.")
        sys.exit(1)

    pending = fb.get_pending_feedback(modality=args.modality)
    if not pending:
        scope = f" for {args.modality}" if args.modality else ""
        print(f"Nothing pending review{scope}.")
        return

    print(f"\n{len(pending)} item(s) pending review, highest priority first.")

    for item in pending:
        case = fb.get_case(item["case_id"])
        pred = fb.get_modality_prediction(item["case_id"], item["modality"])

        print("\n" + "=" * 70)
        print(f"feedback_id={item['feedback_id']}  modality={item['modality']}  priority={item['priority_score']:.3f}")
        print(f"  Why this is prioritized where it is: {item['priority_reason']}")
        print(f"  Model's original prediction: {pred['prediction']!r} (confidence {pred['confidence']:.3f})")
        print(f"  Submitter disputed it, suggesting: {item['submitted_label']!r}")
        _print_case_context(case, item["modality"])

        answer = input("\n  Type the CORRECT label (or 's' to skip, 'q' to quit): ").strip()
        if answer.lower() == "q":
            print("Stopping — remaining items are still pending for next time.")
            return
        if not answer or answer.lower() == "s":
            print("  Skipped — still pending.")
            continue

        result = fb.verify_feedback(item["feedback_id"], verified_label=answer, verified_by=reviewer)
        print(f"  Verified as {answer!r} by {reviewer}.")
        if result["filed_to"]:
            print(f"  Filed for retraining at: {result['filed_to']}")
        if result["retraining_triggered"]:
            print(
                f"  >>> {item['modality']} has crossed its retraining threshold "
                f"({result['threshold']} verified items) — ready to retrain."
            )

    print("\nDone — no more pending items" + (f" for {args.modality}" if args.modality else "") + ".")


if __name__ == "__main__":
    main()
