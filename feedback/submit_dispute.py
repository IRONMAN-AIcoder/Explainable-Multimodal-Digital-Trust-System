"""
submit_dispute.py

Submits disputes against case predictions — the "I think this call was
wrong" step that feeds review_pending_feedback.py's queue. Interactive
by default: lists your recent cases, lets you pick one and a modality,
shows you the model's current prediction for context, and asks what
you believe the correct label actually is. Loops afterward — for a
multi-modality case, it re-offers the SAME case's remaining modalities
so you can dispute several in one sitting, then offers to move to
another case, without needing to re-run this script each time.

This only SUBMITS disputes — it does not verify anything itself (see
review_pending_feedback.py for that, the deliberately separate human-
judgment step that actually confirms a label and files it for
retraining).

Usage:
    python EMDTS/feedback/submit_dispute.py
    python EMDTS/feedback/submit_dispute.py --case-id 3 --modality document --label Safe --submitted-by "your name"

The four flags are all-or-nothing: give all of them for a single,
fully non-interactive submission (e.g. for scripting) — the looping
picker below is skipped entirely in that mode. Leave them all off for
the interactive, looping picker. Run from the parent of EMDTS/ (same
convention as every other script in this project).
"""

import argparse
import json
import os
import sys
from collections import defaultdict

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


class _UserQuit(Exception):
    """Raised when the user types 'q' anywhere in the interactive
    picker, and caught once at the top of main() — cleaner than each
    helper function deciding to end the whole process itself, which
    would make "quit" and "done with this one thing" impossible to
    tell apart from a caller's point of view."""


def _pick_case_interactively(fb) -> int:
    cases = fb.list_recent_cases(limit=20)
    if not cases:
        print("No cases recorded yet — nothing to dispute. Run an analysis first (e.g. test_everything_new.py).")
        sys.exit(1)

    print("\nYour most recent cases:\n")
    for i, case in enumerate(cases, start=1):
        modalities = ", ".join(json.loads(case["available_modalities"]))
        trust = f"  trust={case['overall_trust_score']:.2f}" if case["overall_trust_score"] is not None else ""
        print(f"  [{i}] case_id={case['case_id']}  {case['created_at']}  ({modalities})  verdict={case['overall_verdict']}{trust}")

    while True:
        choice = input(f"\nPick a case [1-{len(cases)}] (or 'q' to quit): ").strip()
        if choice.lower() == "q":
            raise _UserQuit()
        if choice.isdigit() and 1 <= int(choice) <= len(cases):
            return cases[int(choice) - 1]["case_id"]
        print("  Not a valid choice, try again.")


def _pick_modality_interactively(fb, case_id: int, already_disputed: set) -> str:
    """Returns a modality name, or None when the user is done disputing
    modalities within THIS case (types 'done') and wants to move on
    (to another case, or to finish up) rather than quit entirely."""
    case = fb.get_case(case_id)
    modalities = json.loads(case["available_modalities"])

    print(f"\nModalities in case #{case_id}:")
    for i, modality in enumerate(modalities, start=1):
        pred = fb.get_modality_prediction(case_id, modality)
        marker = "  [already disputed this session]" if modality in already_disputed else ""
        print(f"  [{i}] {modality}  —  currently predicted: {pred['prediction']!r} (confidence {pred['confidence']:.3f}){marker}")

    while True:
        choice = input(f"Pick a modality [1-{len(modalities)}], 'done' to finish this case, or 'q' to quit: ").strip()
        if choice.lower() == "q":
            raise _UserQuit()
        if choice.lower() == "done":
            return None
        if choice.isdigit() and 1 <= int(choice) <= len(modalities):
            picked = modalities[int(choice) - 1]
            if picked in already_disputed:
                confirm = input(f"  You already disputed {picked} this session — submit another dispute for it anyway? (y/n): ").strip().lower()
                if confirm != "y":
                    continue
            return picked
        print("  Not a valid choice, try again.")


def _run_interactive(fb, submitted_by: str) -> None:
    disputed_by_case = defaultdict(set)  # persists across cases too, in case the user picks the same case again later

    try:
        while True:
            case_id = _pick_case_interactively(fb)

            while True:
                modality = _pick_modality_interactively(fb, case_id, disputed_by_case[case_id])
                if modality is None:
                    break  # done with this case

                label = input(f"\nWhat do you believe the correct label for {modality} actually is: ").strip()
                if not label:
                    print("  A label is required — skipped.")
                    continue

                result = fb.submit_feedback(case_id, modality, label, submitted_by=submitted_by)
                print(f"  Submitted. feedback_id={result['feedback_id']}, priority={result['priority_score']:.3f} ({result['priority_reason']})")
                disputed_by_case[case_id].add(modality)

            again = input("\nDispute another case? (y/n): ").strip().lower()
            if again != "y":
                break
    except _UserQuit:
        pass

    print("\nDone submitting disputes — review and confirm them with review_pending_feedback.py when you're ready.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case-id", type=int, help="Case to dispute (non-interactive mode)")
    parser.add_argument("--modality", choices=["website", "email", "document", "voice"], help="Modality to dispute (non-interactive mode)")
    parser.add_argument("--label", help="The label you believe is correct (non-interactive mode)")
    parser.add_argument("--submitted-by", default=None, help="Your name/identifier. Asked interactively if omitted.")
    args = parser.parse_args()

    from EMDTS.feedback import repository as fb

    non_interactive = args.case_id is not None and args.modality is not None and args.label is not None
    if not non_interactive and any([args.case_id, args.modality, args.label]):
        parser.error("--case-id, --modality, and --label must all be given together, or all left off for the interactive picker.")

    submitted_by = args.submitted_by or input("Your name/ID: ").strip()
    if not submitted_by:
        print("A name/ID is required.")
        sys.exit(1)

    if non_interactive:
        case_id, modality, label = args.case_id, args.modality, args.label
        case = fb.get_case(case_id)
        if case is None:
            print(f"No case with case_id={case_id}.")
            sys.exit(1)
        pred = fb.get_modality_prediction(case_id, modality)
        if pred is None:
            print(f"Case {case_id} does not include the {modality!r} modality.")
            sys.exit(1)
        print(f"Case #{case_id}, {modality}: currently predicted {pred['prediction']!r} (confidence {pred['confidence']:.3f})")
        result = fb.submit_feedback(case_id, modality, label, submitted_by=submitted_by)
        print(f"\nSubmitted. feedback_id={result['feedback_id']}, priority={result['priority_score']:.3f} ({result['priority_reason']})")
        print("This is now pending — review and confirm it with review_pending_feedback.py when you're ready.")
    else:
        _run_interactive(fb, submitted_by)


if __name__ == "__main__":
    main()
