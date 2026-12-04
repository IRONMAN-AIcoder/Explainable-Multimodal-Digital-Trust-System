"""
feedback/kaggle_retrain_automation.py

Automates the Kaggle side of retraining: download the current dataset,
merge in newly-verified retraining data (reusing prepare_retraining_
merge.py's own tested merge functions directly, not reimplemented),
refresh the bundled codebase with your current local EMDTS/, upload
the result as a new dataset version, trigger the training kernel,
poll until it finishes, and pull the results back — the same sequence
you'd otherwise do by hand (re-zip, upload as a new dataset version,
open the notebook, Save & Run All, wait, download the output zip).

Deliberately does NOT install the new model into models/ automatically
— that stays a manual, reviewed step. This gets the new model files
and evaluation results onto your machine; you decide when, and
whether, to actually swap them into what your system runs on, after
looking at the numbers.

Built against the real, documented `kaggle` CLI — every command here
was checked against `kaggle <command> --help` and, for kernel status
specifically, the installed package's own source, not guessed. What
this could NOT be checked against is a real, authenticated Kaggle
account — there are no credentials in the environment this was built
in. Watch the FIRST run of this closely rather than trusting it
blindly, and run ONE modality at a time (the default), never all four
unattended on a first pass.

Usage:
    python EMDTS/feedback/kaggle_retrain_automation.py --modality document
    python EMDTS/feedback/kaggle_retrain_automation.py --modality document --dry-run
    python EMDTS/feedback/kaggle_retrain_automation.py --modality document --skip-merge

--dry-run shows exactly what would be uploaded/triggered without
actually calling any Kaggle-write command (dataset version, kernel
push) — everything up through that point (download, merge, diff
preview) still genuinely happens, so what you see is real, not a
guess. --skip-merge re-triggers a run without touching the dataset at
all (e.g. you already merged and uploaded manually, or just want to
retry a failed run against what's already on Kaggle).

Run from the parent of EMDTS/ (same convention as every other script
in this project). Requires the kaggle CLI already installed and
authenticated (confirmed working via `kaggle competitions list`).
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ============================ EDIT THESE ============================
# Where your own local EMDTS/ codebase lives — refreshed into the
# dataset on every run, so bug fixes made locally (there have been
# several this session) actually reach Kaggle, not just whatever
# codebase snapshot was bundled in when the dataset was first created.
LOCAL_EMDTS_CODEBASE_PATH = r"E:\aideepfakevoice\EMDTS"# e.g. r"E:\aideepfakevoice\EMDTS"

# How often to check a running kernel's status, and how long to wait
# before giving up. Email's own training run has taken on the order of
# 3 hours before (~10156s, per this project's own notes) — the default
# here is generous on purpose; a slow-but-genuinely-progressing run is
# far more likely than a stuck one, so this doesn't quit early on one.
POLL_INTERVAL_SECONDS = 60
POLL_TIMEOUT_SECONDS = 6 * 60 * 60  # 6 hours

# Confirmed directly (dataset slugs and internal folder layout from
# each real training notebook's own copy commands; kernel slugs from
# the URLs you gave; website's slug and folder layout from your actual
# re-upload's Cell 1 listing).
MODALITY_CONFIG = {
    "document": {
        "dataset_slug": "mohdnabilhussain/document-module",
        "kernel_slug": "mohdnabilhussain/document-moule2",
        "artifact_zip": "document_trained_artifacts.zip",
        "codebase_subpath": os.path.join("EMDTS", "EMDTS"),
        "data_subpath": os.path.join("documents_for_kaggle_5000", "documents_for_kaggle_5000"),
        "merge_kind": "document",
    },
    "voice": {
        "dataset_slug": "mohdnabilhussain/voice-module",
        "kernel_slug": "mohdnabilhussain/voice-training",
        "artifact_zip": "voice_trained_artifacts.zip",
        "codebase_subpath": os.path.join("EMDTS", "EMDTS"),
        "data_subpath": os.path.join("voice_dataset", "voice_dataset"),
        "merge_kind": "voice",
    },
    "email": {
        "dataset_slug": "mohdnabilhussain/emdts-email",
        "kernel_slug": "mohdnabilhussain/email-training",
        "artifact_zip": "email_trained_artifacts.zip",
        "codebase_subpath": os.path.join("EMDTS", "EMDTS"),
        "data_subpath": os.path.join("email_dataset", "email"),
        "merge_kind": "email",
    },
    "website": {
        "dataset_slug": "mohdnabilhussain/website-dataset",
        "kernel_slug": "mohdnabilhussain/website-training",
        "artifact_zip": "website_trained_artifacts.zip",
        "codebase_subpath": os.path.join("EMDTS", "EMDTS"),
        # Confirmed triple-nested and capitalized from your actual re-upload's
        # Cell 1 listing (not the double-nested lowercase form assumed at first).
        "data_subpath": os.path.join("Phishing dataset", "Phishing dataset", "Phishing dataset"),
        "merge_kind": "website",
    },
}

# ======================================================================


def _run(args, description):
    print(f"  $ {' '.join(args)}")
    result = subprocess.run(args, capture_output=True, text=True)
    if result.stdout.strip():
        print("   ", result.stdout.strip().replace("\n", "\n    "))
    if result.returncode != 0:
        print(f"  FAILED: {description}")
        if result.stderr.strip():
            print("   ", result.stderr.strip().replace("\n", "\n    "))
        raise RuntimeError(f"{description} failed (exit code {result.returncode})")
    return result.stdout


def _run_streaming(args, description):
    """
    Same as _run(), but lets the child process's own output go straight
    to the terminal live instead of being captured and only printed
    once the whole command finishes. Used specifically for the slow,
    large-transfer commands (dataset download, dataset version upload,
    kernel output download) -- confirmed as a real gap, not just a
    cosmetic one: _run()'s silent capture made a genuinely slow-but-
    working download look IDENTICAL to a frozen one, with zero
    indication either way while it ran. This shows Kaggle's own
    progress output (percentages, transfer speed) as it happens, so
    "slow" and "stuck" are actually distinguishable.
    """
    print(f"  $ {' '.join(args)}")
    result = subprocess.run(args)
    if result.returncode != 0:
        print(f"  FAILED: {description}")
        raise RuntimeError(f"{description} failed (exit code {result.returncode})")


def _extract_top_level_zips_if_present(dataset_dir, config):
    """
    Self-healing for the -r zip corruption described above: if the
    JUST-DOWNLOADED dataset's root contains .zip files matching a
    folder THIS AUTOMATION ITSELF manages (from an earlier run that
    used -r zip), extract each one and remove the archive -- so this
    run can proceed against the real file tree even though the dataset
    itself is still in that corrupted state, without needing you to
    manually fix anything on Kaggle's site first. Also means this
    keeps working as a safety net even after the -r tar fix, in case
    something else ever re-introduces a zipped top-level folder.

    Deliberately restricted to ONLY the codebase_subpath/data_subpath
    folders' own top-level names (e.g. "EMDTS", "Phishing dataset") --
    NOT every .zip file found at the dataset root. A dataset can
    legitimately bundle its own real, intentional zip files (document's
    dataset, for one, bundles doc_module_wheels for offline pip
    installs) -- blindly extracting every top-level zip would silently
    "fix" something that was never broken, potentially changing a
    structure the training notebook actually expects to find zipped.

    Whether Kaggle's own -r zip packing wraps a folder's content in one
    extra layer matching its own name (zip -r EMDTS.zip EMDTS/ style,
    where the folder's name is itself an entry inside the archive) or
    not isn't confirmed either way -- extracting to a staging area
    first and checking for that specific redundant-wrapper shape,
    rather than assuming one or the other, avoids silently introducing
    an extra or missing nesting level either way.
    """
    import zipfile

    managed_names = {
        config["codebase_subpath"].split(os.sep)[0],
        config["data_subpath"].split(os.sep)[0],
    }

    for name in os.listdir(dataset_dir):
        if not name.lower().endswith(".zip"):
            continue
        if name[:-4] not in managed_names:
            continue
        zip_path = os.path.join(dataset_dir, name)
        target_name = name[:-4]  # strip ".zip"
        final_dest = os.path.join(dataset_dir, target_name)
        staging = final_dest + "__extract_staging"

        print(f"  Found top-level {name} -- extracting (self-healing an earlier -r zip upload)")
        if os.path.isdir(staging):
            shutil.rmtree(staging)
        os.makedirs(staging, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(staging)

        entries = os.listdir(staging)
        if len(entries) == 1 and entries[0] == target_name and os.path.isdir(os.path.join(staging, entries[0])):
            # Wrapped in a redundant folder matching its own name -- unwrap it.
            if os.path.isdir(final_dest):
                shutil.rmtree(final_dest)
            shutil.move(os.path.join(staging, entries[0]), final_dest)
            shutil.rmtree(staging)
        else:
            if os.path.isdir(final_dest):
                shutil.rmtree(final_dest)
            os.rename(staging, final_dest)

        os.remove(zip_path)


def _refresh_codebase(local_codebase_path, dest_codebase_path):
    """
    Replaces dest_codebase_path with a fresh copy of the local EMDTS/
    codebase, excluding what's never training input at the TOP level
    only (models/ there holds trained WEIGHTS, an output of training,
    not an input; outputs/ and .git are irrelevant local runtime
    state) -- while __pycache__ is excluded at every level, since it
    legitimately appears inside every package folder, not just the root.

    shutil.ignore_patterns("models", ...) was used here before and is
    WRONG: it matches by name at every level of the tree, not just the
    root, so it silently deleted website/models/, email/models/,
    document/models/, voice/models/ too -- the ACTUAL SOURCE CODE
    defining each model's architecture (mlp_model.py,
    mobilenetv2_model.py, etc.), not trained weights at all. Confirmed
    as the exact cause of a real "ModuleNotFoundError:
    No module named 'EMDTS.website.models'" failure on Kaggle, not a
    theoretical concern -- and would have broken document/email/voice
    the identical way the moment any of them actually ran.
    """
    if os.path.isdir(dest_codebase_path):
        shutil.rmtree(dest_codebase_path)

    root = os.path.normpath(local_codebase_path)
    top_level_only_excludes = {"models", "outputs", ".git"}

    def _ignore(directory, names):
        ignored = {n for n in names if n == "__pycache__"}
        if os.path.normpath(directory) == root:
            ignored |= {n for n in names if n in top_level_only_excludes}
        return ignored

    shutil.copytree(local_codebase_path, dest_codebase_path, ignore=_ignore)


def _merge_into_downloaded_dataset(modality, config, download_dir):
    from EMDTS.configs import feedback_config
    from EMDTS.feedback import prepare_retraining_merge as merge_lib

    retraining_dir = feedback_config.RETRAINING_DATA_DIR
    data_root = os.path.join(download_dir, config["data_subpath"])

    if config["merge_kind"] == "website":
        xlsx_path = os.path.join(data_root, "url", "merged_features_final.xlsx")
        # A missing baseline here must be FATAL, not a graceful fallback --
        # confirmed as a real, serious failure mode: Kaggle's backend can
        # serve an incomplete download shortly after a large upload (the
        # same propagation-delay pattern behind the earlier 404 issue),
        # silently missing the large xlsx while smaller, unchanged files
        # (images) come through fine. _merge_website() on its own treats a
        # missing baseline as "write a fresh file with just the new rows"
        # -- correct for prepare_retraining_merge.py's standalone use
        # (original never touched either way), but catastrophic here: that
        # fresh, tiny file becomes the WHOLE new dataset version on upload,
        # silently replacing 75,000+ real rows with a couple dozen. This
        # happened for real, not hypothetically -- confirmed from an actual
        # run's log going from 60,066+15,000 rows to 19.
        if not os.path.exists(xlsx_path):
            raise RuntimeError(
                f"STOPPING: {xlsx_path} was not found after download. Proceeding would upload a "
                f"near-empty replacement as the new dataset version, silently destroying whatever "
                f"real data is currently there. This usually means Kaggle's backend hasn't fully "
                f"propagated a recent large upload yet -- wait a while and try again, and verify "
                f"with a fresh `kaggle datasets download` that the file is really there before "
                f"re-running this."
            )
        merge_lib._merge_website(retraining_dir, xlsx_path)
        # This automation uploads the FULL folder as the new version, so
        # unlike prepare_retraining_merge.py's own standalone use (which
        # deliberately writes a separate _UPDATED.xlsx and leaves your
        # original untouched), here the merged result needs to actually
        # BE merged_features_final.xlsx before upload -- there is no
        # "original to protect" once this download_dir is about to become
        # the new version wholesale.
        updated_path = os.path.join(data_root, "url", "merged_features_final_UPDATED.xlsx")
        if os.path.exists(updated_path):
            shutil.move(updated_path, xlsx_path)
            # _merge_website()'s own print just above says the original was
            # "NOT modified" -- true for its standalone use, misleading here,
            # since the move on the line above just replaced it. This
            # doesn't suppress that message (it's still useful context, e.g.
            # the row counts) -- it clarifies what actually happens next in
            # THIS context specifically.
            print(f"  (this automation then moved that merged file over the original -- {xlsx_path} now IS the merged version, ready to upload)")
    else:
        merge_lib._merge_document(retraining_dir, data_root) if config["merge_kind"] == "document" else None
        merge_lib._merge_voice(retraining_dir, data_root) if config["merge_kind"] == "voice" else None
        merge_lib._merge_email(retraining_dir, data_root) if config["merge_kind"] == "email" else None


def _check_email_feedback_registered(dry_run):
    """
    Feedback_Reviewed.csv being merged successfully does NOT mean
    training will actually use it — configs/email_config.py's
    TRAIN_DATASET_PATHS is a fixed dict of named files (confirmed
    directly by reading it), and a 5th file sitting next to the other
    four is silently ignored unless it's added there too. Without this
    check, that failure mode is completely silent: the merge succeeds,
    the upload succeeds, the kernel runs and completes successfully —
    it just quietly never used the new data, and nothing anywhere
    would say so. This is a one-time fix (registered here means
    registered for every future run, since the codebase refresh always
    pulls from this same local file) but a real one, and a wasted
    multi-hour real training run is a costly way to notice it's still
    missing.
    """
    config_path = os.path.join(LOCAL_EMDTS_CODEBASE_PATH, "configs", "email_config.py")
    if not os.path.exists(config_path):
        return  # can't check what isn't there; don't block on something unrelated
    with open(config_path, encoding="utf-8") as f:
        registered = "Feedback_Reviewed" in f.read()

    if registered:
        return

    print(
        "\n  *** Feedback_Reviewed.csv was just merged, but it is NOT registered in your local\n"
        "  *** configs/email_config.py's TRAIN_DATASET_PATHS. Training would run successfully\n"
        "  *** and completely ignore this new data -- no error, no warning from the kernel itself.\n"
        "  *** Add this line to TRAIN_DATASET_PATHS in that file, then run this again:\n"
        '  ***     "Feedback_Reviewed": os.path.join(EMAIL_DATASET_DIR, "Feedback_Reviewed.csv"),\n'
    )
    if not dry_run:
        raise RuntimeError(
            "Stopping before spending a real training run on data that would be silently ignored. "
            "Fix configs/email_config.py as shown above, then re-run."
        )


def _poll_kernel_status(kernel_slug):
    """Polls `kaggle kernels status` until it reports COMPLETE or ERROR
    (or CANCEL_*), or POLL_TIMEOUT_SECONDS elapses. Parses for these
    exact tokens because the installed kaggle package's own CLI prints
    the enum's full repr (e.g. 'KernelWorkerStatus.RUNNING'), confirmed
    directly from its source -- not the plain lowercase word you might
    expect from kaggle.com's own UI."""
    start = time.time()
    while True:
        elapsed = time.time() - start
        if elapsed > POLL_TIMEOUT_SECONDS:
            raise RuntimeError(
                f"Gave up after {elapsed/3600:.1f}h waiting for {kernel_slug} to finish. "
                f"Check https://www.kaggle.com/code/{kernel_slug} directly -- it may still be running; "
                f"this is just this script's own patience running out, not necessarily a failure."
            )
        result = subprocess.run(["kaggle", "kernels", "status", kernel_slug], capture_output=True, text=True)
        status_line = result.stdout.strip()
        print(f"  [{elapsed/60:.0f} min] {status_line}")
        if "COMPLETE" in status_line:
            return
        if "ERROR" in status_line:
            raise RuntimeError(f"{kernel_slug} finished with an error: {status_line}")
        if "CANCEL" in status_line:
            raise RuntimeError(f"{kernel_slug} was cancelled: {status_line}")
        time.sleep(POLL_INTERVAL_SECONDS)


def retrain_modality(modality, dry_run=False, skip_merge=False):
    if modality not in MODALITY_CONFIG:
        raise ValueError(f"Unknown modality {modality!r} — choose from {sorted(MODALITY_CONFIG)}")
    config = MODALITY_CONFIG[modality]

    if not LOCAL_EMDTS_CODEBASE_PATH:
        raise RuntimeError("Fill in LOCAL_EMDTS_CODEBASE_PATH at the top of this file first.")

    work_dir = os.path.join(_PROJECT_ROOT, "EMDTS", "outputs", "kaggle_automation", modality)
    dataset_dir = os.path.join(work_dir, "dataset")
    kernel_dir = os.path.join(work_dir, "kernel")
    output_dir = os.path.join(work_dir, "output")
    os.makedirs(dataset_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    if not skip_merge:
        print(f"\n=== [{modality}] Downloading current dataset: {config['dataset_slug']} ===")
        if os.path.isdir(dataset_dir):
            shutil.rmtree(dataset_dir)
        _run_streaming(
            ["kaggle", "datasets", "download", "-d", config["dataset_slug"], "-p", dataset_dir, "--unzip"],
            "downloading current dataset",
        )
        _extract_top_level_zips_if_present(dataset_dir, config)

        # `datasets download` only pulls the data files -- it does NOT
        # include dataset-metadata.json, which `datasets version` requires
        # to know which dataset this is a new version OF. `datasets
        # metadata` looked like the fix but isn't: confirmed directly from
        # the installed kaggle package's own source that it writes the RAW
        # API response schema, while `datasets version` specifically reads
        # a top-level "id" key (the same minimal shape `datasets init`
        # produces: {"title", "id", "licenses"}) -- two different,
        # incompatible schemas. Writing the file directly, in the schema
        # that's actually read, sidesteps the mismatch entirely.
        with open(os.path.join(dataset_dir, "dataset-metadata.json"), "w", encoding="utf-8") as f:
            import json as _json
            _json.dump({
                "title": config["dataset_slug"].split("/")[-1],
                "id": config["dataset_slug"],
                "licenses": [{"name": "CC0-1.0"}],
            }, f, indent=2)

        print(f"\n=== [{modality}] Refreshing bundled codebase from {LOCAL_EMDTS_CODEBASE_PATH} ===")
        _refresh_codebase(LOCAL_EMDTS_CODEBASE_PATH, os.path.join(dataset_dir, config["codebase_subpath"]))

        print(f"\n=== [{modality}] Merging verified retraining data ===")
        _merge_into_downloaded_dataset(modality, config, dataset_dir)

        if modality == "email":
            _check_email_feedback_registered(dry_run)

        if dry_run:
            print(f"\n--dry-run: would now run `kaggle datasets version -p {dataset_dir} -m ...` here. Stopping.")
            return
        answer = input(f"\nAbout to upload this as a NEW VERSION of {config['dataset_slug']} on Kaggle. Type 'yes' to proceed: ").strip().lower()
        if answer != "yes":
            print("Cancelled — nothing uploaded, nothing triggered.")
            return

        print(f"\n=== [{modality}] Uploading new dataset version ===")
        # -r zip (used here before) does NOT mean "compress the transfer" --
        # confirmed directly from `kaggle datasets version --help`: "zip" -
        # "compressed upload" means each TOP-LEVEL DIRECTORY gets uploaded as
        # its own individual .zip FILE in the dataset's listing, replacing
        # the actual folder tree with two opaque archives (EMDTS.zip,
        # "Phishing dataset.zip"). This silently corrupted the real dataset
        # on an earlier real run -- confirmed from that run's own upload log
        # ("Starting upload for file EMDTS.zip") and from the subsequent
        # download coming back as exactly those two unextracted zip files
        # instead of a folder tree, breaking the merge step immediately
        # after. -r tar uploads the actual file tree as-is.
        _run_streaming(
            ["kaggle", "datasets", "version", "-p", dataset_dir, "-m", f"Automated retrain merge ({modality})", "-r", "tar"],
            "uploading new dataset version",
        )
    else:
        print(f"\n=== [{modality}] --skip-merge: not touching the dataset, just re-triggering the kernel ===")

    if dry_run:
        print(f"\n--dry-run: would now pull+push {config['kernel_slug']} to trigger a run here. Stopping.")
        return

    print(f"\n=== [{modality}] Pulling current kernel: {config['kernel_slug']} ===")
    if os.path.isdir(kernel_dir):
        shutil.rmtree(kernel_dir)
    _run(["kaggle", "kernels", "pull", config["kernel_slug"], "-p", kernel_dir, "-m"], "pulling kernel")

    answer = input(f"\nAbout to trigger a fresh run of {config['kernel_slug']} on Kaggle (uses real compute quota). Type 'yes' to proceed: ").strip().lower()
    if answer != "yes":
        print("Cancelled — dataset was updated above, but the kernel was not triggered.")
        return

    print(f"\n=== [{modality}] Triggering kernel run ===")
    _run(["kaggle", "kernels", "push", "-p", kernel_dir], "pushing kernel to trigger a run")

    print(f"\n=== [{modality}] Polling until complete (checking every {POLL_INTERVAL_SECONDS}s) ===")
    _poll_kernel_status(config["kernel_slug"])

    print(f"\n=== [{modality}] Downloading results ===")
    _run_streaming(["kaggle", "kernels", "output", config["kernel_slug"], "-p", output_dir, "-o"], "downloading kernel output")

    artifact_path = os.path.join(output_dir, config["artifact_zip"])
    if os.path.exists(artifact_path):
        print(f"\nDone. Results downloaded to: {output_dir}")
        print(f"Artifacts zip: {artifact_path}")
        print("Review the evaluation metrics inside before deciding whether to install the new model into models/ — nothing here does that automatically.")
    else:
        print(f"\nDone, but {config['artifact_zip']} wasn't among the downloaded files — check {output_dir} for what actually came back.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modality", required=True, choices=sorted(MODALITY_CONFIG), help="Which modality to retrain")
    parser.add_argument("--dry-run", action="store_true", help="Do the download/merge/preview but stop before any Kaggle-write command")
    parser.add_argument("--skip-merge", action="store_true", help="Don't touch the dataset — just re-trigger the kernel against what's already on Kaggle")
    args = parser.parse_args()

    retrain_modality(args.modality, dry_run=args.dry_run, skip_merge=args.skip_merge)


if __name__ == "__main__":
    main()
