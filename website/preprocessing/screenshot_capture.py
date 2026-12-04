"""
screenshot_capture.py

Automated screenshot capture for the Website Module's Screenshot Model.
Implements the runtime capture pipeline:

    User URL -> Launch Headless Browser -> Load Website -> Wait for Page
    Load -> Capture Screenshot -> Save Temporary Image -> (caller runs
    MobileNetV2) -> Delete Temporary Image

The user never supplies a screenshot directly — this module captures it
automatically via a headless browser (Selenium + Chrome/Chromium).

The screenshot exists only temporarily during analysis: callers should use
the `capture_screenshot` context manager (preferred) so the temp file is
guaranteed to be deleted even if inference raises an exception, or call
`delete_screenshot` explicitly if they use `capture_screenshot_to_file`
directly.

Error handling: unreachable hosts, TLS errors, timeouts, and browser
crashes are all caught and re-raised as `ScreenshotCaptureError` with a
clear message, per the project's requirement to fail gracefully rather
than crash.
"""

import os
import sys
import time
import uuid
from contextlib import contextmanager
from typing import Iterator

from selenium import webdriver
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.chrome.options import Options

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
    SCREENSHOT_CAPTURE_TIMEOUT_SECONDS,
    SCREENSHOT_PAGE_LOAD_WAIT_SECONDS,
    SCREENSHOT_TEMP_DIR,
    SCREENSHOT_WINDOW_SIZE,
)


class ScreenshotCaptureError(Exception):
    """Raised when a website's screenshot cannot be captured."""


def _build_headless_driver() -> webdriver.Chrome:
    """
    Construct a headless Chrome/Chromium WebDriver instance configured for
    unattended, sandboxed screenshot capture.

    Raises:
        ScreenshotCaptureError: if the browser cannot be started (e.g.
            Chrome/Chromium is not installed on this machine).
    """
    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument(
        f"--window-size={SCREENSHOT_WINDOW_SIZE[0]},{SCREENSHOT_WINDOW_SIZE[1]}"
    )
    # Reduce fingerprint-based blocking / noisy automation banners.
    options.add_argument("--disable-blink-features=AutomationControlled")

    try:
        driver = webdriver.Chrome(options=options)
    except WebDriverException as exc:
        raise ScreenshotCaptureError(
            "Could not start headless Chrome/Chromium. Ensure Chrome or "
            "Chromium and a matching chromedriver are installed and on "
            f"PATH. Original error: {exc}"
        ) from exc

    driver.set_page_load_timeout(SCREENSHOT_CAPTURE_TIMEOUT_SECONDS)
    return driver


def capture_screenshot_to_file(url: str) -> str:
    """
    Launch a headless browser, load the given URL, wait for the page to
    settle, and save a full-window screenshot to a uniquely-named temp
    file under SCREENSHOT_TEMP_DIR.

    Args:
        url: The URL to screenshot (should already include a scheme).

    Returns:
        Absolute path to the saved PNG screenshot. Caller is responsible
        for deleting it (use `capture_screenshot` context manager instead
        to have this handled automatically).

    Raises:
        ScreenshotCaptureError: on any browser launch failure, navigation
            timeout, unreachable host, or unexpected WebDriver error.
    """
    os.makedirs(SCREENSHOT_TEMP_DIR, exist_ok=True)
    output_path = os.path.join(SCREENSHOT_TEMP_DIR, f"{uuid.uuid4().hex}.png")

    driver = None
    try:
        driver = _build_headless_driver()
        try:
            driver.get(url)
        except TimeoutException as exc:
            raise ScreenshotCaptureError(
                f"Timed out loading {url!r} after "
                f"{SCREENSHOT_CAPTURE_TIMEOUT_SECONDS}s."
            ) from exc
        except WebDriverException as exc:
            raise ScreenshotCaptureError(
                f"Failed to load {url!r} (unreachable host, DNS failure, "
                f"or TLS error). Original error: {exc}"
            ) from exc

        # Allow dynamic content (JS-rendered login forms, brand logos,
        # lazy-loaded images) to finish rendering before capturing.
        time.sleep(SCREENSHOT_PAGE_LOAD_WAIT_SECONDS)

        success = driver.save_screenshot(output_path)
        if not success or not os.path.exists(output_path):
            raise ScreenshotCaptureError(
                f"Screenshot capture reported failure for {url!r}."
            )

        return output_path

    except ScreenshotCaptureError:
        raise
    except Exception as exc:  # noqa: BLE001 — must never crash the pipeline
        raise ScreenshotCaptureError(
            f"Unexpected error capturing screenshot for {url!r}: {exc}"
        ) from exc
    finally:
        if driver is not None:
            try:
                driver.quit()
            except Exception:
                pass  # best-effort cleanup; never let this mask the real error


def delete_screenshot(path: str) -> None:
    """Delete a temporary screenshot file, ignoring errors if already gone."""
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


@contextmanager
def capture_screenshot(url: str) -> Iterator[str]:
    """
    Context manager wrapping capture_screenshot_to_file that guarantees the
    temporary screenshot file is deleted afterward, even if the caller's
    inference code raises an exception.

    Usage:
        with capture_screenshot(url) as screenshot_path:
            prediction = screenshot_model.predict(screenshot_path)
    """
    path = capture_screenshot_to_file(url)
    try:
        yield path
    finally:
        delete_screenshot(path)


if __name__ == "__main__":
    test_url = sys.argv[1] if len(sys.argv) > 1 else "https://example.com"
    with capture_screenshot(test_url) as path:
        print(f"Captured screenshot to: {path}")
        print(f"File exists during context: {os.path.exists(path)}")
    print(f"File exists after context (should be False): {os.path.exists(path)}")
