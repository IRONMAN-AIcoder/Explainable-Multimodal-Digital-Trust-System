"""
prepare_retraining_merge.py

Merges configs.feedback_config.RETRAINING_DATA_DIR (correctly labeled,
reviewer-verified data — see feedback/review_pending_feedback.py) into
LOCAL copies of each modality's real training dataset, ready to re-zip
and upload as a new Kaggle Dataset version. Confirmed against the
actual training notebooks and loading code, not assumed:

    document: files copied straight into the matching label subfolder
              (Benign_HTML, Malicious_PDF, etc.) — document's loader
              scans these directories directly, so this needs no code
              changes at all.
    voice:    .wav files copied into prototype_dataset/real/ or
              .../fake/ — voice's loader globs these directories
              directly too, so this also needs no code changes.
    email:    appended as a NEW file (Feedback_Reviewed.csv) rather
              than touching CEAS_08/SpamAssasin/Nigerian_Fraud/Enron
              directly — configs/email_config.py's TRAIN_DATASET_PATHS
              is a FIXED dict of exactly those 4 named files, so a 5th
              file needs one line added there (both in your local copy
              and the copy bundled into the Kaggle Dataset) — printed
              at the end of this script, not applied automatically.
    website:  converted from features.csv to a NEW .xlsx (never
              overwrites your original merged_features_final.xlsx) —
              you decide when to replace it after reviewing.

This only prepares LOCAL files. It never touches Kaggle itself —
uploading the result as a new Dataset version and re-running your
training notebook stays a deliberate step you do yourself.

EDIT THESE with your real local dataset paths, then run:
    python EMDTS/feedback/prepare_retraining_merge.py

Run from the parent of EMDTS/ (same convention as every other script
in this project).
"""

import os
import shutil
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ============================ EDIT THESE ============================
# Each should point at the folder on YOUR machine that mirrors what's
# inside the matching Kaggle Dataset — i.e. what you'd re-zip and
# upload as a new dataset version. Leave any as "" to skip that
# modality.

DOCUMENT_DATASET_ROOT = r"E:\aideepfakevoice\emdts_dataset_multi\document\documents_for_kaggle_5000"   # e.g. r"E:\aideepfakevoice\documents_for_kaggle_5000\documents_for_kaggle_5000"
VOICE_DATASET_ROOT = r"E:\aideepfakevoice\emdts_dataset_multi\voice"      # e.g. r"E:\aideepfakevoice\emdts_dataset\voice"  (the folder CONTAINING prototype_dataset\)
EMAIL_DATASET_ROOT = r"E:\aideepfakevoice\emdts_dataset_multi\email"     # e.g. r"E:\aideepfakevoice\emdts_dataset\email"  (the folder containing CEAS_08.csv etc.)
WEBSITE_DATASET_XLSX = r"E:\aideepfakevoice\emdts_dataset_multi\website\Phishing dataset\Phishing dataset\url\merged_features_final.xlsx"    # e.g. r"E:\aideepfakevoice\emdts_dataset\website\...\merged_features_final.xlsx"

# ======================================================================


def _copy_tree_merge(src_dir: str, dest_dir: str) -> tuple:
    """
    Copies every file from src_dir into dest_dir. Every file this
    script ever copies is named case_<id>.<ext> — that naming is ours
    alone, nothing else in the pipeline produces it — so a file already
    sitting at that exact destination name can only mean one thing:
    this case was already merged in a previous run of this script, not
    an unrelated coincidental name clash. Running this script twice
    (e.g. re-running it after reviewing a few more cases) must not
    duplicate everything merged the first time, so those are SKIPPED,
    not renamed and copied again.

    Returns (copied_count, skipped_count).
    """
    os.makedirs(dest_dir, exist_ok=True)
    copied = 0
    skipped = 0
    for name in sorted(os.listdir(src_dir)):
        src_path = os.path.join(src_dir, name)
        if not os.path.isfile(src_path):
            continue
        dest_path = os.path.join(dest_dir, name)
        if os.path.exists(dest_path):
            skipped += 1
            continue
        shutil.copy2(src_path, dest_path)
        copied += 1
    return copied, skipped


def _autofit_columns(xlsx_path: str) -> None:
    """
    pandas.DataFrame.to_excel() writes every column at Excel's generic
    default width, with no header styling at all — it only ever writes
    raw values, never formatting. That's what actually caused the
    "alignment looks wrong" symptom: not a bug in the data itself, but
    genuinely un-sized columns making long values (URLs, longer column
    names) look cramped or cut off next to the original file, which had
    real column widths. Widens each column to fit its longest value
    (header included) and makes the header row bold, so the merged file
    reads the same way the original did.
    """
    import openpyxl

    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb.active
    for cell in ws[1]:
        cell.font = openpyxl.styles.Font(bold=True)
    for col_cells in ws.columns:
        longest = max((len(str(cell.value)) for cell in col_cells if cell.value is not None), default=8)
        ws.column_dimensions[col_cells[0].column_letter].width = min(longest + 2, 60)
    wb.save(xlsx_path)


def _merge_document(retraining_dir: str, dataset_root: str) -> None:
    document_dir = os.path.join(retraining_dir, "document")
    if not os.path.isdir(document_dir) or not dataset_root:
        return
    print("\n=== Document ===")
    for label_folder in sorted(os.listdir(document_dir)):
        src = os.path.join(document_dir, label_folder)
        if not os.path.isdir(src):
            continue
        dest = os.path.join(dataset_root, label_folder)
        if not os.path.isdir(dest):
            print(
                f"  WARNING: {dest} doesn't exist in your local dataset — skipping {label_folder!r} "
                f"(check DOCUMENT_DATASET_ROOT, and that this is a label folder name your dataset actually uses)"
            )
            continue
        copied, skipped = _copy_tree_merge(src, dest)
        skip_note = f", {skipped} already merged (skipped)" if skipped else ""
        print(f"  {label_folder}: copied {copied} file(s) into {dest}{skip_note}")


def _merge_voice(retraining_dir: str, dataset_root: str) -> None:
    voice_dir = os.path.join(retraining_dir, "voice")
    if not os.path.isdir(voice_dir) or not dataset_root:
        return
    print("\n=== Voice ===")
    prototype_dir = os.path.join(dataset_root, "prototype_dataset")
    for label_folder in sorted(os.listdir(voice_dir)):
        src = os.path.join(voice_dir, label_folder)
        if not os.path.isdir(src):
            continue
        dest = os.path.join(prototype_dir, label_folder)
        if not os.path.isdir(dest):
            print(f"  WARNING: {dest} doesn't exist — expected prototype_dataset\\real or prototype_dataset\\fake. Skipping.")
            continue
        copied, skipped = _copy_tree_merge(src, dest)
        skip_note = f", {skipped} already merged (skipped)" if skipped else ""
        print(f"  {label_folder}: copied {copied} file(s) into {dest}{skip_note}")


def _merge_email(retraining_dir: str, dataset_root: str) -> None:
    csv_path = os.path.join(retraining_dir, "email", "dataset.csv")
    if not os.path.exists(csv_path) or not dataset_root:
        return
    print("\n=== Email ===")
    import pandas as pd

    new_rows = pd.read_csv(csv_path)
    dest_path = os.path.join(dataset_root, "Feedback_Reviewed.csv")
    skipped = 0
    if os.path.exists(dest_path):
        existing = pd.read_csv(dest_path)
        # Every row carries the case_id it was filed from (see
        # repository.py's _file_verified_case_for_retraining) — a case_id
        # already present in the destination means this exact case was
        # merged in a previous run, so re-appending it would duplicate
        # that training example. Filtered out here rather than relying on
        # any other signal, since case_id is the one thing guaranteed
        # unique per verified case.
        if "case_id" in existing.columns:
            already_merged = set(existing["case_id"])
            before = len(new_rows)
            new_rows = new_rows[~new_rows["case_id"].isin(already_merged)]
            skipped = before - len(new_rows)
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        combined = new_rows
    combined.to_csv(dest_path, index=False)
    skip_note = f", {skipped} already merged (skipped)" if skipped else ""
    print(f"  Wrote {len(combined)} total row(s) ({len(new_rows)} new{skip_note}) to {dest_path}")
    print("  NOT auto-registered — add this line to configs/email_config.py's TRAIN_DATASET_PATHS")
    print("  (both your local copy AND the copy bundled into the Kaggle Dataset):")
    print('      "Feedback_Reviewed": os.path.join(EMAIL_DATASET_DIR, "Feedback_Reviewed.csv"),')


def _merge_website(retraining_dir: str, dataset_xlsx_path: str) -> None:
    if not dataset_xlsx_path:
        return
    print("\n=== Website ===")

    if os.path.isdir(dataset_xlsx_path):
        # A common, easy-to-make mistake: pointing WEBSITE_DATASET_XLSX at
        # the dataset FOLDER instead of the actual .xlsx file inside it.
        # pandas.read_excel() would otherwise try to open that folder as
        # if it were a file — on Windows this raises a confusing
        # "PermissionError: Permission denied" (not a clear "this is a
        # directory" error the way it would on Linux/Mac), which gives no
        # hint at all about what actually went wrong. Catching it here
        # with a clear, specific message instead.
        print(
            f"  ERROR: WEBSITE_DATASET_XLSX is set to a FOLDER, not a file:\n"
            f"    {dataset_xlsx_path}\n"
            f"  It needs to point at the actual .xlsx file itself, e.g.:\n"
            f"    {os.path.join(dataset_xlsx_path, 'url', 'merged_features_final.xlsx')}"
        )
        return

    csv_path = os.path.join(retraining_dir, "website", "features.csv")
    if os.path.exists(csv_path):
        import pandas as pd

        new_rows = pd.read_csv(csv_path)
        base, ext = os.path.splitext(dataset_xlsx_path)
        out_path = f"{base}_UPDATED{ext}"

        # The baseline for dedup is the PREVIOUS _UPDATED file when one
        # exists, not the pristine original every time — the original is
        # never touched (by design) and never gains a case_id column, so
        # checking it alone would never catch anything merged in an
        # earlier run of this script, and duplicates from that run would
        # silently reappear here.
        skipped = 0
        baseline_path = out_path if os.path.exists(out_path) else dataset_xlsx_path
        if os.path.exists(baseline_path):
            existing = pd.read_excel(baseline_path)
            if "case_id" in existing.columns:
                already_merged = set(existing["case_id"].dropna())
                before = len(new_rows)
                new_rows = new_rows[~new_rows["case_id"].isin(already_merged)]
                skipped = before - len(new_rows)
            combined = pd.concat([existing, new_rows], ignore_index=True)
        else:
            print(f"  WARNING: {dataset_xlsx_path} doesn't exist — writing a new file with only the reviewed rows.")
            combined = new_rows
        # pandas.to_excel() does NOT create missing parent directories --
        # confirmed as a real crash (OSError: Cannot save file into a
        # non-existent directory), not a theoretical concern, when the
        # target url/ folder didn't exist yet in a freshly-downloaded
        # dataset. Legitimate whenever this runs against a dataset that
        # genuinely doesn't have this path yet, not just the corrupted-zip
        # case that originally surfaced it.
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        combined.to_excel(out_path, index=False)
        _autofit_columns(out_path)
        skip_note = f", {skipped} already merged (skipped)" if skipped else ""
        print(f"  URL features: wrote {len(combined)} total row(s) ({len(new_rows)} new{skip_note}) to {out_path}")
        print(f"  Your original {dataset_xlsx_path} was NOT modified — review the _UPDATED file, then")
        print("  replace the original yourself once you're satisfied.")
    else:
        print("  (no features.csv — no verified URL feedback to merge)")

    # Screenshots: derived from dataset_xlsx_path itself, not a separate
    # EDIT THESE field — configs/website_config.py confirms url/ and
    # image/ are sibling folders under the same
    # ".../phishing dataset/phishing dataset/" root, so
    # "<root>/url/merged_features_final.xlsx" and "<root>/image/train/<label>/"
    # are two path segments apart. Goes into image/train/ specifically,
    # never val/ or test/ — those exist to evaluate the model honestly,
    # and quietly growing them with new data would contaminate that.
    screenshots_dir = os.path.join(retraining_dir, "website", "screenshots")
    if os.path.isdir(screenshots_dir):
        phishing_dataset_root = os.path.dirname(os.path.dirname(dataset_xlsx_path))
        image_train_dir = os.path.join(phishing_dataset_root, "image", "train")
        for label_folder in sorted(os.listdir(screenshots_dir)):
            src = os.path.join(screenshots_dir, label_folder)
            if not os.path.isdir(src):
                continue
            dest = os.path.join(image_train_dir, label_folder)
            if not os.path.isdir(dest):
                print(
                    f"  WARNING: {dest} doesn't exist — expected image/train/legitimate or "
                    f"image/train/phishing under {phishing_dataset_root}. Skipping screenshots for {label_folder!r}."
                )
                continue
            copied, skipped = _copy_tree_merge(src, dest)
            skip_note = f", {skipped} already merged (skipped)" if skipped else ""
            print(f"  Screenshots ({label_folder}): copied {copied} file(s) into {dest}{skip_note}")
    else:
        print("  (no screenshots/ folder — no verified screenshots to merge)")


def main():
    from EMDTS.configs import feedback_config

    retraining_dir = feedback_config.RETRAINING_DATA_DIR
    if not os.path.isdir(retraining_dir):
        print(f"{retraining_dir} doesn't exist — nothing verified yet to merge. Review some feedback with review_pending_feedback.py first.")
        return

    if not any([DOCUMENT_DATASET_ROOT, VOICE_DATASET_ROOT, EMAIL_DATASET_ROOT, WEBSITE_DATASET_XLSX]):
        print("Fill in at least one of the EDIT THESE paths at the top of this file first.")
        return

    _merge_document(retraining_dir, DOCUMENT_DATASET_ROOT)
    _merge_voice(retraining_dir, VOICE_DATASET_ROOT)
    _merge_email(retraining_dir, EMAIL_DATASET_ROOT)
    _merge_website(retraining_dir, WEBSITE_DATASET_XLSX)

    print("\nDone. Nothing was uploaded anywhere — re-zip the updated local folder(s) and upload as a")
    print("new Kaggle Dataset version yourself when you're ready, then re-run the training notebook.")


if __name__ == "__main__":
    main()
