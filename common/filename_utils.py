"""
common/filename_utils.py

Keeps a person's ORIGINAL file name (e.g. "Invoice_March.docx") alive
through the whole pipeline instead of replacing it with a random or
generic one along the way. Before this, the name was lost in two places:
the webapp saved every upload as "<random hex>.<ext>", and the Feedback
Repository then re-copied it as "document.<ext>" / "audio.<ext>" — so
anything that displayed a file by name (the results page, the combined
LLM explanation) could only ever say "document.docx".

Names are sanitized, not replaced: only characters that are invalid in
a Windows/Unix file name (or dangerous in a path) are changed, so
non-English names (Tamil, Arabic, accented Latin, ...) survive intact —
deliberately NOT werkzeug's secure_filename(), which strips every
non-ASCII character and can turn a legitimate name into an empty string.

The extension is always preserved exactly as given: downstream code
(document format detection, audio-extension validation, retraining-label
mapping) keys off os.path.splitext() of the stored path, so truncating or
rewriting it would silently change behavior.
"""

import os
import re
import tempfile

# Characters invalid in Windows file names (the strictest common case) plus
# ASCII control characters. Path separators are included on purpose: a name
# like "..\\..\\evil.docx" must never be able to escape its directory.
_INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

# Names Windows refuses to create regardless of extension.
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}

DEFAULT_MAX_LENGTH = 120

# Windows' classic MAX_PATH is 260 characters for the WHOLE path (folders +
# file name), and Python does not lift it by default — a path over it makes
# open()/shutil.copy2() fail with a confusing FileNotFoundError. Staying a
# little under it leaves headroom for the "document_" collision prefix.
WINDOWS_PATH_BUDGET = 240
# Below this much room left for the name, a "real" name would be truncated
# past recognition — callers fall back to their short generic name instead.
MIN_NAME_LENGTH = 24
# No supported file extension is anywhere near this long; capping it only
# guarantees the length bound below can always be met.
MAX_EXTENSION_LENGTH = 16


def sanitize_filename(name, fallback: str, max_length: int = DEFAULT_MAX_LENGTH) -> str:
    """
    Returns a safe on-disk version of `name`, or `fallback` if nothing
    usable is left (empty, None, only invalid characters, "." / "..").

    - Any directory part is dropped (both "/" and "\\" separators — a
      browser or email client on Windows can send either).
    - Invalid characters become "_".
    - Trailing dots/spaces are removed (Windows silently strips them,
      which can make two different names collide).
    - A reserved Windows device name as the base ("CON.docx") is
      prefixed with "_".
    - Over-long names are truncated in the base only, never the extension.
    """
    if not name:
        return fallback

    base = os.path.basename(str(name).replace("\\", "/"))
    base = _INVALID_CHARS.sub("_", base).strip().rstrip(". ")
    if not base or base in (".", ".."):
        return fallback

    stem, ext = os.path.splitext(base)
    ext = ext[:MAX_EXTENSION_LENGTH]
    if stem.upper() in _WINDOWS_RESERVED:
        stem = "_" + stem
    if len(stem) + len(ext) > max_length:
        stem = stem[: max(1, max_length - len(ext))]

    return (stem + ext) or fallback


def fit_filename(directory: str, name, fallback: str, reserve: int = 0, hard_limit: int = DEFAULT_MAX_LENGTH) -> str:
    """
    sanitize_filename(), but also guarantees directory + name stays within
    WINDOWS_PATH_BUDGET characters, so a long real name can never be the
    reason a file fails to save on Windows. `reserve` is room kept free for
    a prefix the caller might add (e.g. the repository's "document_").
    If the directory is already so deep there's no useful room left, returns
    `fallback` (the short generic name the code used before real names were
    kept) — so this can never do worse than the previous behavior.
    """
    room = WINDOWS_PATH_BUDGET - len(os.path.abspath(directory)) - 1 - reserve
    if room < MIN_NAME_LENGTH:
        return fallback
    return sanitize_filename(name, fallback, max_length=min(hard_limit, room))


def named_temp_path(original_name, fallback: str, prefix: str = "emdts_artifact_") -> str:
    """
    Creates a fresh, uniquely-named temporary DIRECTORY and returns the
    path of a not-yet-existing file inside it carrying the (sanitized)
    original name. Unlike tempfile.mkstemp(), the file's own name is the
    real one — uniqueness comes from the directory instead, so two
    attachments both called "scan.pdf" can't collide.

    The caller writes the file; whoever cleans up should remove the file
    and then its (now empty) parent directory — see
    artifact_extraction/extract_artifacts.py's cleanup_temp_artifacts().
    """
    directory = tempfile.mkdtemp(prefix=prefix)
    return os.path.join(directory, fit_filename(directory, original_name, fallback))
