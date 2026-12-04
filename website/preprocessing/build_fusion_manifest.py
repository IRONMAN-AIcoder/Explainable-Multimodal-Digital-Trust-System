"""
build_fusion_manifest.py

Automatically builds the paired test manifest needed for Experiment 3
(Fusion) and the ablation study, by exploiting the fact that this
dataset's screenshot filenames encode their source domain:

    <numeric_id>_<domain>.<ext>   e.g. "9740_www.unitedcinemas.jp.jpg"

For each screenshot in the test split:
    1. Parse the domain out of the filename.
    2. Reconstruct a URL ("https://<domain>").
    3. Run the SAME live feature-extraction pipeline used at real-time
       inference (website.preprocessing.url_feature_extractor) — lexical
       + DNS + WHOIS — to get its 17-feature vector.
    4. Pair that vector with the screenshot's file path and its
       folder-derived label (legitimate/phishing).

Writes the result to configs.FUSION_TEST_MANIFEST_CSV.

Note on temporal drift: this dataset was presumably collected at some
point in the past. Domains — especially phishing domains — get taken
down quickly, so a meaningful fraction of lookups here may legitimately
fail DNS/WHOIS and fall back to their documented sentinel values
(dns_resolvable=0, domain_age=-1, etc.). That's expected behavior, not a
bug: it reflects the real state of those domains today, which is exactly
what the runtime inference pipeline would also see if asked to analyze
them right now.

DNS/WHOIS lookups are network round-trips, so this runs them concurrently
via a thread pool (I/O-bound work, so Python threads are effective here
despite the GIL).

Usage:
    python website/preprocessing/build_fusion_manifest.py
    python website/preprocessing/build_fusion_manifest.py --max-per-class 300
    python website/preprocessing/build_fusion_manifest.py --max-per-class 0   # full split, no cap
    python website/preprocessing/build_fusion_manifest.py --split val
"""

import argparse
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import pandas as pd

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Insert the PARENT of EMDTS/ (not EMDTS/ itself) onto sys.path, and import
# everything as "EMDTS.<pkg>...". This is deliberate: EMDTS/email/ would
# otherwise shadow Python's standard library `email` module the moment
# EMDTS/ is on sys.path, breaking anything (ours or a dependency's) that
# does `import email` for the rest of the process.
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.website_config import (  # noqa: E402
    FEATURE_COLUMNS,
    FUSION_TEST_MANIFEST_CSV,
    MANIFEST_MAX_PER_CLASS,
    MANIFEST_MAX_WORKERS,
    SCREENSHOT_DATASET_DIR,
)
from EMDTS.website.preprocessing.url_feature_extractor import extract_url_features  # noqa: E402

_FILENAME_PATTERN = re.compile(r"^\d+_(.+)$")
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def extract_domain_from_filename(filename: str) -> Optional[str]:
    """
    Parse the source domain out of a screenshot filename following the
    "<numeric_id>_<domain>.<ext>" convention.

    Returns None if the filename doesn't match the expected pattern
    (logged and skipped by the caller, rather than crashing the whole run).
    """
    stem, ext = os.path.splitext(filename)
    if ext.lower() not in _IMAGE_EXTENSIONS:
        return None
    match = _FILENAME_PATTERN.match(stem)
    return match.group(1) if match else None


def collect_split_files(split_dir: str, max_per_class: int) -> list:
    """
    Walk <split_dir>/<class_name>/*.jpg and return a list of
    (file_path, class_name, domain) tuples, applying max_per_class cap
    (0 = no cap) per class subfolder.
    """
    entries = []
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    for class_name in sorted(os.listdir(split_dir)):
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_dir):
            continue

        filenames = sorted(os.listdir(class_dir))
        skipped_unparsed = 0
        class_entries = []
        for filename in filenames:
            domain = extract_domain_from_filename(filename)
            if domain is None:
                skipped_unparsed += 1
                continue
            class_entries.append((os.path.join(class_dir, filename), class_name, domain))

        if max_per_class and max_per_class > 0:
            class_entries = class_entries[:max_per_class]

        print(
            f"  {class_name}: {len(class_entries)} usable files "
            f"({skipped_unparsed} skipped — filename didn't match "
            f"'<id>_<domain>.<ext>')"
        )
        entries.extend(class_entries)

    return entries


def _extract_features_for_entry(entry):
    """Worker function for the thread pool: run the full feature pipeline for one domain."""
    file_path, class_name, domain = entry
    url = f"https://{domain}"
    try:
        feature_dict = extract_url_features(url)
        feature_dict.pop("_hostname", None)
        return {
            **feature_dict,
            "screenshot_path": file_path,
            "label": class_name,
            "_domain": domain,
            "_error": None,
        }
    except Exception as exc:  # noqa: BLE001 — one bad domain must not kill the whole run
        return {"_domain": domain, "_error": str(exc), "screenshot_path": file_path}


def build_manifest(split: str = "test", max_per_class: int = MANIFEST_MAX_PER_CLASS) -> pd.DataFrame:
    split_dir = os.path.join(SCREENSHOT_DATASET_DIR, split)
    print(f"Scanning {split_dir} ...")
    entries = collect_split_files(split_dir, max_per_class)
    print(f"\nTotal paired samples to process: {len(entries)}")
    print(f"Running live URL feature extraction with {MANIFEST_MAX_WORKERS} "
          f"concurrent workers (DNS + WHOIS lookups) — this may take a while...\n")

    results = []
    errors = []
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=MANIFEST_MAX_WORKERS) as executor:
        futures = {executor.submit(_extract_features_for_entry, e): e for e in entries}
        for i, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            if result.get("_error"):
                errors.append(result)
            else:
                results.append(result)
            if i % 25 == 0 or i == len(entries):
                elapsed = time.time() - start_time
                print(f"  Processed {i}/{len(entries)} ({elapsed:.1f}s elapsed)")

    print(f"\nDone in {time.time() - start_time:.1f}s. "
          f"Succeeded: {len(results)} | Failed: {len(errors)}")

    if errors:
        print("Sample of failures (domain: error):")
        for e in errors[:5]:
            print(f"  {e['_domain']}: {e['_error']}")

    if not results:
        raise RuntimeError(
            "No samples were successfully processed — check network access "
            "and the SCREENSHOT_DATASET_DIR path."
        )

    df = pd.DataFrame(results)
    ordered_cols = FEATURE_COLUMNS + ["screenshot_path", "label"]
    return df[ordered_cols]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", default="test", choices=["train", "val", "test"],
        help="Which screenshot split to build the manifest from (default: test).",
    )
    parser.add_argument(
        "--max-per-class", type=int, default=MANIFEST_MAX_PER_CLASS,
        help=f"Cap on samples per class (0 = no cap, use full split). "
             f"Default: {MANIFEST_MAX_PER_CLASS}.",
    )
    parser.add_argument(
        "--output", default=FUSION_TEST_MANIFEST_CSV,
        help="Output CSV path (default: configs.FUSION_TEST_MANIFEST_CSV).",
    )
    args = parser.parse_args()

    df = build_manifest(split=args.split, max_per_class=args.max_per_class)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nManifest written to: {args.output}")
    print(f"Rows: {len(df)}")
    print(f"Label distribution:\n{df['label'].value_counts()}")

    dead_domain_count = (df["dns_resolvable"] == 0).sum()
    if dead_domain_count > 0:
        print(
            f"\nNote: {dead_domain_count}/{len(df)} domains did not resolve via "
            f"DNS at manifest-build time (dns_resolvable=0) — likely domains "
            f"taken down since this dataset was collected. Their DNS/WHOIS "
            f"features are the documented sentinel fallback values; this is "
            f"expected, not an error."
        )


if __name__ == "__main__":
    main()
