"""
url_feature_extractor.py

Extracts the canonical 17-feature vector from a raw URL string, exactly as
defined in configs.website_config.FEATURE_COLUMNS. This module implements
the runtime feature-extraction pipeline:

    User URL -> URL Parsing -> Lexical Feature Extraction ->
    DNS Lookup -> WHOIS Lookup -> Feature Vector

This module performs extraction ONLY. It does not scale features, encode
labels, or run any model — that is the responsibility of
website.preprocessing.data_preprocessing (training-time) and
website.inference.url_mlp_inference (inference-time), which both consume
this module's output.

The user never supplies features directly; only a raw URL string. Every
feature below is derived automatically.

All network-dependent lookups (DNS, WHOIS) are wrapped in error handling
so a single failed lookup degrades gracefully to a documented fallback
value instead of crashing the pipeline.
"""

import math
import os
import socket
import sys
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import dns.resolver
import tldextract
import whois

# Ensure the project root (EMDTS/) is importable regardless of the current
# working directory or how this module is invoked.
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
    DNS_TIMEOUT_SECONDS,
    FEATURE_COLUMNS,
    WHOIS_TIMEOUT_SECONDS,
)

# Use tldextract's bundled offline public-suffix snapshot rather than
# attempting a live fetch on every call. This keeps feature extraction fast
# and immune to transient network/DNS failures when reaching
# publicsuffix.org, in line with the project's error-handling requirements.
_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ensure_scheme(url: str) -> str:
    """Prepend https:// if the URL has no scheme, so urlparse works correctly."""
    url = url.strip()
    if not url:
        raise ValueError("URL must be a non-empty string.")
    if "://" not in url:
        url = "https://" + url
    return url


def _calculate_entropy(text: str) -> float:
    """Shannon entropy of a string's characters. Returns 0.0 for empty input."""
    if not text:
        return 0.0
    freq: Dict[str, int] = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    length = len(text)
    entropy = 0.0
    for count in freq.values():
        p = count / length
        entropy -= p * math.log2(p)
    return entropy


def _digit_ratio(text: str) -> float:
    if not text:
        return 0.0
    digits = sum(ch.isdigit() for ch in text)
    return digits / len(text)


# ---------------------------------------------------------------------------
# Lexical features (no network access required)
# ---------------------------------------------------------------------------
def extract_lexical_features(url: str) -> Dict[str, Any]:
    """
    Extract all lexical (string-based) features from a URL.

    Returns a dict with keys:
        entropy, url_length, num_www, digit_ratio_url, num_subdomains,
        hostname_length, num_dots, num_hyphens, digit_ratio_hostname,
        prefix_suffix, num_question_marks, num_equal_signs
    """
    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    ext = _TLD_EXTRACTOR(url)

    subdomain_parts = [p for p in ext.subdomain.split(".") if p] if ext.subdomain else []

    features = {
        "entropy": _calculate_entropy(url),
        "url_length": len(url),
        "num_www": url.lower().count("www"),
        "digit_ratio_url": _digit_ratio(url),
        "num_subdomains": len(subdomain_parts),
        "hostname_length": len(hostname),
        "num_dots": hostname.count("."),
        "num_hyphens": url.count("-"),
        "digit_ratio_hostname": _digit_ratio(hostname),
        # Prefix-Suffix: presence of a hyphen in the registrable domain is a
        # classic phishing indicator (e.g. "paypal-secure-login.com").
        "prefix_suffix": 1 if "-" in hostname else 0,
        "num_question_marks": url.count("?"),
        "num_equal_signs": url.count("="),
    }
    return features


# ---------------------------------------------------------------------------
# WHOIS feature
# ---------------------------------------------------------------------------
def extract_whois_features(hostname: str) -> Dict[str, Any]:
    """
    Extract WHOIS-based features (currently: domain_age in days).

    Returns dict with key: domain_age
    Falls back to domain_age = -1 if the WHOIS lookup fails, the registrar
    does not expose creation date, or the lookup times out. -1 is a
    deliberate out-of-distribution sentinel (real ages are >= 0) rather
    than a silent 0, so downstream models/scalers can distinguish
    "unknown age" from "brand new domain".
    """
    import datetime as _dt

    domain_age_days = -1
    try:
        socket.setdefaulttimeout(WHOIS_TIMEOUT_SECONDS)
        record = whois.whois(hostname)
        creation_date = record.creation_date

        # python-whois sometimes returns a list of dates; take the earliest.
        if isinstance(creation_date, list):
            creation_date = min([d for d in creation_date if d is not None], default=None)

        if isinstance(creation_date, _dt.datetime):
            now = _dt.datetime.now(creation_date.tzinfo) if creation_date.tzinfo else _dt.datetime.now()
            domain_age_days = max((now - creation_date).days, 0)
        elif isinstance(creation_date, _dt.date):
            domain_age_days = max((_dt.date.today() - creation_date).days, 0)
    except Exception:
        # WHOIS failures (rate limiting, unsupported TLD, network issues,
        # privacy-protected registrars) must never crash the pipeline.
        domain_age_days = -1
    finally:
        socket.setdefaulttimeout(None)

    return {"domain_age": domain_age_days}


# ---------------------------------------------------------------------------
# DNS features
# ---------------------------------------------------------------------------
def extract_dns_features(hostname: str) -> Dict[str, Any]:
    """
    Extract DNS-based features via A and NS record lookups.

    Returns dict with keys: dns_resolvable, num_ip_addresses, ttl,
    num_name_servers

    Fallback values on any DNS failure: dns_resolvable=0, num_ip_addresses=0,
    ttl=-1, num_name_servers=0. These are deliberate sentinels indicating
    "could not resolve" rather than legitimate zero-valued measurements.
    """
    resolver = dns.resolver.Resolver()
    resolver.timeout = DNS_TIMEOUT_SECONDS
    resolver.lifetime = DNS_TIMEOUT_SECONDS

    dns_resolvable = 0
    num_ip_addresses = 0
    ttl = -1
    num_name_servers = 0

    try:
        answer = resolver.resolve(hostname, "A")
        num_ip_addresses = len(answer)
        ttl = answer.rrset.ttl if answer.rrset is not None else -1
        dns_resolvable = 1
    except Exception:
        dns_resolvable = 0
        num_ip_addresses = 0
        ttl = -1

    try:
        ns_answer = resolver.resolve(hostname, "NS")
        num_name_servers = len(ns_answer)
    except Exception:
        num_name_servers = 0

    return {
        "dns_resolvable": dns_resolvable,
        "num_ip_addresses": num_ip_addresses,
        "ttl": ttl,
        "num_name_servers": num_name_servers,
    }


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def extract_url_features(url: str) -> Dict[str, Any]:
    """
    Run the complete runtime feature-extraction pipeline for a single URL:
    URL Parsing -> Lexical Features -> DNS Lookup -> WHOIS Lookup ->
    17-dimensional feature dict.

    Args:
        url: Raw URL string as provided by the user, e.g. "https://example.com".

    Returns:
        A dict containing exactly the keys in FEATURE_COLUMNS, in that
        canonical order (dicts preserve insertion order in Python 3.7+),
        plus the resolved hostname under "_hostname" for logging/evidence
        purposes (NOT a model feature — excluded from FEATURE_COLUMNS).

    Raises:
        ValueError: if the URL is empty or has no parsable hostname.
    """
    url = _ensure_scheme(url)
    parsed = urlparse(url)
    hostname = parsed.hostname

    if not hostname:
        raise ValueError(f"Could not extract a hostname from URL: {url!r}")

    lexical = extract_lexical_features(url)
    whois_features = extract_whois_features(hostname)
    dns_features = extract_dns_features(hostname)

    combined: Dict[str, Any] = {}
    combined.update(lexical)
    combined.update(whois_features)
    combined.update(dns_features)

    # Enforce canonical ordering and completeness.
    ordered_features = {col: combined[col] for col in FEATURE_COLUMNS}
    ordered_features["_hostname"] = hostname
    return ordered_features


def features_to_vector(feature_dict: Dict[str, Any]) -> list:
    """
    Convert a feature dict (as returned by extract_url_features) into a
    plain ordered list of numeric values matching FEATURE_COLUMNS, ready
    for scaling and model input.
    """
    return [float(feature_dict[col]) for col in FEATURE_COLUMNS]


if __name__ == "__main__":
    # Simple manual smoke test (lexical part works fully offline; DNS/WHOIS
    # depend on network access from wherever this script actually runs).
    test_url = "https://example.com/login?user=1&session=abc"
    print("Lexical features only (offline-safe check):")
    print(extract_lexical_features(test_url))
