"""
build_supplementary_url_dataset.py

Converts raw labeled URL files (label\\turl per line — e.g. train.txt,
val.txt, test.txt, or any .txt files found in SUPPLEMENTARY_URL_RAW_DIR)
into the canonical 17-feature schema, by running every URL through THIS
project's own live extract_url_features() pipeline (the exact same code
path used at real inference time in url_mlp_inference.py) — not a
different, unknown extraction methodology like whatever produced
merged_features_final.xlsx. This guarantees the supplementary training
data's features are consistent with how the trained model will actually
be queried at inference time.

Live DNS/WHOIS lookups are network round-trips, so this runs them
concurrently via a thread pool (matching the same approach used for
build_fusion_manifest.py and the Voice Module's ElevenLabs manifest).
Some URLs will be unreachable (dead domains, malformed entries, etc.) —
those are skipped with a per-URL error rather than aborting the whole run.

Usage:
    python website/preprocessing/build_supplementary_url_dataset.py
    python website/preprocessing/build_supplementary_url_dataset.py --max-per-file 5000
"""

import argparse
import glob
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PROJECT_PARENT = os.path.dirname(_PROJECT_ROOT)
if _PROJECT_PARENT not in sys.path:
    sys.path.insert(0, _PROJECT_PARENT)

from EMDTS.configs.website_config import (  # noqa: E402
    FEATURE_COLUMNS,
    SUPPLEMENTARY_URL_EXTRACTED_CSV,
    SUPPLEMENTARY_URL_MAX_PER_FILE,
    SUPPLEMENTARY_URL_MAX_WORKERS,
    SUPPLEMENTARY_URL_RAW_DIR,
)
from EMDTS.website.preprocessing.url_feature_extractor import (  # noqa: E402
    extract_url_features,
)


def parse_raw_files(raw_dir: str, max_per_file: int) -> pd.DataFrame:
    """
    Parse every .txt file in raw_dir as "label\\turl" per line.

    Returns:
        DataFrame with columns: label, url, source_file
    """
    txt_files = sorted(glob.glob(os.path.join(raw_dir, "*.txt")))
    if not txt_files:
        raise FileNotFoundError(
            f"No .txt files found in {raw_dir}. Place your raw labeled URL "
            f"files there (label<TAB>url per line) before running this script."
        )

    rows = []
    for path in txt_files:
        count_this_file = 0
        with open(path, encoding="utf-8", errors="replace") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) != 2:
                    print(f"  WARNING: {os.path.basename(path)} line {line_num} "
                          f"doesn't match 'label<TAB>url' format — skipping: "
                          f"{line[:80]!r}")
                    continue
                label, url = parts[0].strip().lower(), parts[1].strip()
                if label not in ("legitimate", "phishing"):
                    print(f"  WARNING: {os.path.basename(path)} line {line_num} "
                          f"has unrecognized label {label!r} — skipping")
                    continue
                rows.append({"label": label, "url": url, "source_file": os.path.basename(path)})
                count_this_file += 1
                if max_per_file and count_this_file >= max_per_file:
                    break
        print(f"  {os.path.basename(path)}: {count_this_file} URLs parsed")

    return pd.DataFrame(rows)


def _extract_one(row):
    """Worker function: run one URL through the live extraction pipeline."""
    try:
        feature_dict = extract_url_features(row["url"])
        feature_dict.pop("_hostname", None)
        return {**feature_dict, "label": row["label"], "url": row["url"], "_error": None}
    except Exception as exc:  # noqa: BLE001 — one bad URL must not kill the whole run
        return {"url": row["url"], "label": row["label"], "_error": str(exc)}


def extract_all(url_df: pd.DataFrame, max_workers: int) -> pd.DataFrame:
    results, errors = [], []
    start = time.time()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_extract_one, row): row for _, row in url_df.iterrows()}
        for i, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            if result.get("_error"):
                errors.append(result)
            else:
                results.append(result)
            if i % 100 == 0 or i == len(url_df):
                elapsed = time.time() - start
                rate = i / elapsed if elapsed > 0 else 0
                remaining = (len(url_df) - i) / rate if rate > 0 else float("inf")
                print(f"  Processed {i}/{len(url_df)} "
                      f"({elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining)")

    print(f"\nDone in {time.time()-start:.1f}s. "
          f"Succeeded: {len(results)} | Failed: {len(errors)}")
    if errors:
        print("Sample of failures:")
        for e in errors[:5]:
            print(f"  {e['url'][:80]}: {e['_error']}")

    if not results:
        raise RuntimeError("No URLs were successfully processed.")

    df = pd.DataFrame(results)
    return df[FEATURE_COLUMNS + ["label", "url"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-per-file", type=int, default=SUPPLEMENTARY_URL_MAX_PER_FILE,
        help="Cap on URLs processed per input .txt file (0 = no cap). "
             f"Default: {SUPPLEMENTARY_URL_MAX_PER_FILE}.",
    )
    parser.add_argument(
        "--max-workers", type=int, default=SUPPLEMENTARY_URL_MAX_WORKERS,
        help=f"Concurrent extraction workers. Default: {SUPPLEMENTARY_URL_MAX_WORKERS}.",
    )
    parser.add_argument(
        "--output", default=SUPPLEMENTARY_URL_EXTRACTED_CSV,
        help="Output CSV path.",
    )
    args = parser.parse_args()

    print(f"Parsing raw URL files from {SUPPLEMENTARY_URL_RAW_DIR} ...")
    url_df = parse_raw_files(SUPPLEMENTARY_URL_RAW_DIR, args.max_per_file)
    print(f"\nTotal URLs to process: {len(url_df)}")
    print(url_df["label"].value_counts())

    print(f"\nExtracting features via the live production pipeline "
          f"({args.max_workers} concurrent workers — DNS + WHOIS lookups, "
          f"this will take a while)...\n")
    features_df = extract_all(url_df, args.max_workers)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    features_df.to_csv(args.output, index=False)
    print(f"\nExtracted features saved to: {args.output}")
    print(f"Rows: {len(features_df)}")
    print(f"Label distribution:\n{features_df['label'].value_counts()}")

    dead_count = (features_df["dns_resolvable"] == 0).sum()
    if dead_count > 0:
        print(f"\nNote: {dead_count}/{len(features_df)} URLs did not resolve via "
              f"DNS at extraction time (dns_resolvable=0) — likely dead/expired "
              f"domains in this dataset (it may be a few years old). Their "
              f"DNS/WHOIS features are the documented sentinel fallback values; "
              f"this is expected, not an error.")


if __name__ == "__main__":
    main()
