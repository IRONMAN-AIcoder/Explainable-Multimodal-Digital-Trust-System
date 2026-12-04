"""
check_retraining_status.py

Read-only status check across all four modalities: how much verified
feedback each has accumulated since its last retraining trigger, and
whether any have crossed the threshold. Nothing here writes, deletes,
or retrains anything — it just reads get_retraining_status() for each
modality and prints a summary.

verify_feedback() already detects and LOGS when a modality crosses
RETRAINING_THRESHOLD (see repository.py / retraining_events table) —
but that's a signal, not an action. Nothing in this project currently
merges retraining_data/ into the real training dataset or re-runs a
module's training script automatically, and that's deliberate: this
repository was scoped to detect and signal the trigger, not to own
retraining code for four different model architectures. Once a
modality shows READY below, retraining it is still a manual step —
merge configs.feedback_config.RETRAINING_DATA_DIR/<modality>/ into
that module's real training dataset (see each configs/<modality>_
config.py for the exact expected location and folder/column naming),
then run that module's own training/train_*.py script.

Usage:
    python EMDTS/feedback/check_retraining_status.py

Run from the parent of EMDTS/ (same convention as every other script
in this project).
"""

import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def main():
    from EMDTS.feedback.repository import VALID_MODALITIES, get_retraining_status

    print("Retraining status by modality:\n")
    any_ready = False
    for modality in sorted(VALID_MODALITIES):
        status = get_retraining_status(modality)
        count, threshold = status["verified_feedback_count_since_last_trigger"], status["threshold"]
        ready = count >= threshold
        any_ready = any_ready or ready
        bar_len = 20
        filled = min(bar_len, round(bar_len * count / threshold))
        bar = "#" * filled + "-" * (bar_len - filled)
        flag = "  <-- READY" if ready else ""
        print(f"  {modality:10s} [{bar}] {count}/{threshold}{flag}")
        if status["last_retraining_event"]:
            event = status["last_retraining_event"]
            print(f"             last triggered: {event['triggered_at']} ({event['verified_feedback_count']} items)")

    print()
    if any_ready:
        print("At least one modality has crossed its threshold. See this script's own docstring")
        print("for what retraining actually still requires — it is NOT automatic yet.")
    else:
        print("Nothing has crossed its threshold yet.")


if __name__ == "__main__":
    main()
