"""
fix_legacy_website_columns.py

One-time fix for retraining_data/website/features.csv rows written
BEFORE repository.py's _website_feature_label_to_key() bug was fixed —
those rows have the right VALUES under the WRONG column headers (e.g.
"digit_ratio_url" instead of the real "ratio_digits_url"). This
renames the columns in place; it does not touch row values, does not
touch the database, and does not affect document/voice/email at all,
since the bug was isolated to website's column naming specifically.

Not something you'll need again after running it once — every website
case verified from now on already gets the correct column names
directly from the fixed repository.py.

Makes a .bak copy of the original file before overwriting it.

Usage:
    python EMDTS/feedback/fix_legacy_website_columns.py

Run from the parent of EMDTS/ (same convention as every other script
in this project).
"""

import os
import shutil
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def main():
    from EMDTS.configs import feedback_config
    from EMDTS.configs.website_config import RAW_COLUMN_ALIASES

    csv_path = os.path.join(feedback_config.RETRAINING_DATA_DIR, "website", "features.csv")
    if not os.path.exists(csv_path):
        print(f"{csv_path} doesn't exist — nothing to fix.")
        return

    import pandas as pd

    df = pd.read_csv(csv_path)
    # internal_name -> raw_name (the same direction repository.py's fix uses)
    rename_map = {internal: raw for raw, internal in RAW_COLUMN_ALIASES.items()}
    columns_to_fix = [c for c in df.columns if c in rename_map]

    if not columns_to_fix:
        print(f"{csv_path} already uses the correct column names — nothing to fix.")
        return

    print(f"Found {len(df)} row(s) in {csv_path}.")
    print("Columns to rename:")
    for old in columns_to_fix:
        print(f"  {old}  ->  {rename_map[old]}")

    answer = input("\nType 'yes' to rename these columns in place: ").strip().lower()
    if answer != "yes":
        print("Cancelled — nothing was changed.")
        return

    backup_path = csv_path + ".bak"
    shutil.copy2(csv_path, backup_path)
    print(f"Backed up original to {backup_path}")

    df = df.rename(columns=rename_map)
    df.to_csv(csv_path, index=False)
    print(f"Fixed {csv_path} in place — {len(columns_to_fix)} column(s) renamed, {len(df)} row(s) preserved unchanged.")


if __name__ == "__main__":
    main()
