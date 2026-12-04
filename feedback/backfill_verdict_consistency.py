"""
feedback/backfill_verdict_consistency.py

One-time fix for cases recorded BEFORE repository.py's record_case()
started deriving overall_verdict from the final, penalty-adjusted
trust_score. Before that fix, overall_verdict came straight from HAEG's
own Level 3 node, which has no knowledge of the contradiction penalty
(that's computed later, by Trust Score Generator) — so a case could
genuinely show "Trustworthy" next to a sub-50 trust_score whenever a
contradiction penalty was large enough to pull the raw risk average's
verdict across the 50-point line.

This does NOT touch haeg_json, trust_score_json, or overall_trust_score
— those were always correct. It only re-derives the overall_verdict
COLUMN for every existing case, using the exact same rule record_case()
now applies at write time: Risk if overall_trust_score < 50, else
Trustworthy (falling back to whatever's already stored when
overall_trust_score is NULL, since there's nothing to re-derive from).

Usage (run from the parent of EMDTS/, same convention as every other
script in this project):
    python EMDTS/feedback/backfill_verdict_consistency.py           # dry run, shows what would change
    python EMDTS/feedback/backfill_verdict_consistency.py --apply   # actually writes the fix
"""

import argparse
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from EMDTS.feedback import repository as fb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Actually write the fix (default is a dry run).")
    args = parser.parse_args()

    with fb.get_connection() as conn:
        rows = conn.execute(
            "SELECT case_id, overall_verdict, overall_trust_score FROM cases ORDER BY case_id"
        ).fetchall()

        changes = []
        for row in rows:
            if row["overall_trust_score"] is None:
                continue  # nothing to re-derive from — leave as-is
            correct_verdict = "Risk" if row["overall_trust_score"] < 50 else "Trustworthy"
            if correct_verdict != row["overall_verdict"]:
                changes.append((row["case_id"], row["overall_verdict"], correct_verdict, row["overall_trust_score"]))

        if not changes:
            print("Nothing to fix — every case's overall_verdict already matches its overall_trust_score.")
            return

        print(f"{len(changes)} case(s) with an inconsistent verdict:")
        for case_id, old, new, score in changes:
            print(f"  case #{case_id}: {old!r} -> {new!r} (trust_score={score:.2f})")

        if not args.apply:
            print("\nDry run only — nothing written. Re-run with --apply to fix these.")
            return

        for case_id, _old, new, _score in changes:
            conn.execute("UPDATE cases SET overall_verdict = ? WHERE case_id = ?", (new, case_id))
        conn.commit()
        print(f"\nFixed {len(changes)} case(s).")


if __name__ == "__main__":
    sys.exit(main())
