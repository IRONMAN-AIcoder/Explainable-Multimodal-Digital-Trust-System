"""
csv_loader.py

Robust CSV loading for the Email Module's datasets. Some of the larger
files (observed: TREC_05, TREC_06) contain rows with unmatched quote
characters in the email body text, which breaks pandas' default C parser
with a buffer-overflow error. This tries progressively more permissive
parsing strategies rather than failing outright.
"""

import csv

import pandas as pd


def robust_read_csv(path: str) -> pd.DataFrame:
    """
    Read a CSV file, falling back to more permissive (slower) parsing
    strategies if the default fast parser chokes on malformed rows
    (typically unmatched quote characters in free-text fields like email
    bodies).

    Strategies tried in order:
        1. Default C engine (fast).
        2. Python engine, skipping unparseable rows.
        3. Python engine with quoting disabled entirely, skipping
           unparseable rows — most permissive, last resort.

    Raises:
        ValueError: if all strategies fail.
    """
    try:
        return pd.read_csv(path)
    except Exception as first_exc:
        pass

    try:
        return pd.read_csv(path, engine="python", on_bad_lines="skip")
    except Exception:
        pass

    try:
        return pd.read_csv(
            path, engine="python", quoting=csv.QUOTE_NONE, on_bad_lines="skip"
        )
    except Exception as final_exc:
        raise ValueError(
            f"Could not parse {path} with any strategy (tried default, "
            f"python-engine skip-bad-lines, and no-quoting skip-bad-lines). "
            f"Last error: {final_exc}"
        ) from first_exc
