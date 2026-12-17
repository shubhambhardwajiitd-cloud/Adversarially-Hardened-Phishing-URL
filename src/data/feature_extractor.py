"""
feature_extractor.py
Converts a raw URL string into a 28-dimensional numpy feature vector.

All 28 features are documented in config.py and the project reference doc.
WHOIS lookups are LRU-cached to avoid rate-limiting.
"""

import math
import re
import sys
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config

# ── Optional WHOIS (graceful fallback if unavailable) ─────────────────────────
try:
    import whois as whois_lib
    _WHOIS_AVAILABLE = True
except ImportError:
    _WHOIS_AVAILABLE = False

# ── Optional tldextract ────────────────────────────────────────────────────────
try:
    import tldextract as tldextract_lib
    _TLDEXTRACT_AVAILABLE = True
except ImportError:
    _TLDEXTRACT_AVAILABLE = False

# ── IP regex ───────────────────────────────────────────────────────────────────
_IP_RE = re.compile(
    r"^(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)$"
)


# ─────────────────────────────────────────────────────────────────────────────
# WHOIS helper (cached)
# ─────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=config.WHOIS_CACHE_SIZE)
def _get_domain_age_days(domain: str) -> int:
    """Return domain age in days, or -1 if unknown / WHOIS unavailable."""
    if not _WHOIS_AVAILABLE:
        return -1
    try:
        w = whois_lib.whois(domain)
        creation = w.creation_date
        if isinstance(creation, list):
            creation = creation[0]
        if creation is None:
            return -1
        return max(0, (datetime.now() - creation).days)
    except Exception:
        return -1


# ─────────────────────────────────────────────────────────────────────────────
# Pure-python helpers (no external deps)
# ─────────────────────────────────────────────────────────────────────────────

def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    total = len(s)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def _longest_consonant_run(s: str) -> int:
    vowels = set("aeiouAEIOU")
    max_run = cur = 0
    for ch in s:
        if ch.isalpha() and ch not in vowels:
            cur += 1
            max_run = max(max_run, cur)
        else:
            cur = 0
    return max_run


def _get_tld(domain: str) -> str:
    """Return the TLD including the dot, e.g. '.com'."""
    if _TLDEXTRACT_AVAILABLE:
        ext = tldextract_lib.extract(domain)
        return f".{ext.suffix}" if ext.suffix else ""
    # fallback: last segment after final dot
    parts = domain.split(".")
    return f".{parts[-1]}" if len(parts) > 1 else ""


def _count_subdomains(domain: str) -> int:
    """
    Return subdomain depth.
    e.g.  secure.paypal.com → 1 subdomain ('secure')
          a.b.evil.tk       → 2 subdomains ('a', 'b')
    """
    if _TLDEXTRACT_AVAILABLE:
        ext = tldextract_lib.extract(domain)
        sub = ext.subdomain
        if not sub:
            return 0
        return len(sub.split("."))
    # fallback: total dots minus 1 (assuming one dot = registrable domain + tld)
    return max(0, domain.count(".") - 1)


# ─────────────────────────────────────────────────────────────────────────────
# Main extractor
# ─────────────────────────────────────────────────────────────────────────────

class URLFeatureExtractor:
    """
    Stateless URL → 28-feature numpy array converter.

    Parameters
    ----------
    tranco_domains : set[str] | None
        Pre-loaded Tranco domain set for O(1) membership check.
        If None, `domain_in_tranco` will always be 0.
    use_whois : bool
        Whether to perform live WHOIS lookups.  Disable during batch
        training to avoid rate-limits; enable at inference time.
    """

    FEATURE_NAMES: list[str] = [
    # length-based (0-3)
    "url_length",
    "domain_length",
    "path_length",
    "query_length",
    # count-based (4-14)
    "num_dots",
    "num_hyphens",
    "num_slashes",
    "num_at_symbols",
    "num_special_chars",
    "num_digits_in_domain",
    "num_subdomains",
    # entropy (11)
    "domain_entropy",
    # boolean (12-17)
    "has_https",
    "has_ip_address",
    "has_port",
    "has_double_slash",
    "tld_is_suspicious",        
    # reputation (17-18)
    "domain_age_days",
    "domain_in_tranco",
    # ratio (19-21)
    "digit_ratio",
    "vowel_ratio",
    "consonant_cluster_max",
    # extra structural (22-25)
    "url_depth",
    "has_redirect",
    "tld_length",
    "num_params",               
]
    assert len(FEATURE_NAMES) == config.NUM_FEATURES, (
        f"FEATURE_NAMES has {len(FEATURE_NAMES)} entries but NUM_FEATURES={config.NUM_FEATURES}"
    )

    def __init__(
        self,
        tranco_domains: set[str] | None = None,
        use_whois: bool = False,
    ):
        self.tranco_domains = tranco_domains or set()
        self.use_whois = use_whois

    # ── Public API ────────────────────────────────────────────────────────────

    def extract(self, url: str) -> np.ndarray:
        """Convert a single URL to a float32 feature vector of length NUM_FEATURES."""
        try:
            return self._extract_safe(url)
        except Exception:
            # Malformed URL — return zeros rather than crashing
            return np.zeros(config.NUM_FEATURES, dtype=np.float32)

    def extract_batch(self, urls: list[str]) -> np.ndarray:
        """
        Convert a list of URLs to a 2-D array of shape (N, NUM_FEATURES).
        """
        vectors = [self.extract(u) for u in urls]
        return np.stack(vectors).astype(np.float32)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _extract_safe(self, url: str) -> np.ndarray:
        parsed   = urlparse(url)
        domain   = parsed.netloc.lower()
        path     = parsed.path or ""
        query    = parsed.query or ""
        scheme   = parsed.scheme.lower()

        # strip port from domain if present
        domain_no_port = domain.split(":")[0]
        tld = _get_tld(domain_no_port)

        # ── length features ──────────────────────────────────────────────────
        url_length    = float(len(url))
        domain_length = float(len(domain_no_port))
        path_length   = float(len(path))
        query_length  = float(len(query))

        # ── count features ───────────────────────────────────────────────────
        num_dots             = float(url.count("."))
        num_hyphens          = float(domain_no_port.count("-"))
        num_slashes          = float(url.count("/"))
        num_at_symbols       = float(url.count("@"))
        num_special_chars    = float(sum(url.count(c) for c in "!$%&?="))
        num_digits_in_domain = float(sum(ch.isdigit() for ch in domain_no_port))
        num_subdomains       = float(_count_subdomains(domain_no_port))

        # ── entropy ──────────────────────────────────────────────────────────
        domain_entropy = _shannon_entropy(domain_no_port)

        # ── boolean features ─────────────────────────────────────────────────
        has_https       = float(scheme == "https")
        has_ip_address  = float(bool(_IP_RE.match(domain_no_port)))
        has_port        = float(bool(parsed.port))
        has_double_slash = float("//" in path)
        has_at_symbol   = float("@" in url)
        tld_is_suspicious = float(tld in config.SUSPICIOUS_TLDS)

        # ── reputation ───────────────────────────────────────────────────────
        if self.use_whois:
            domain_age_days = float(_get_domain_age_days(domain_no_port))
        else:
            domain_age_days = -1.0  # sentinel; normaliser handles it

        domain_in_tranco = float(domain_no_port in self.tranco_domains)

        # ── ratio features ───────────────────────────────────────────────────
        d_len         = max(len(domain_no_port), 1)
        digit_ratio   = num_digits_in_domain / d_len
        vowels        = sum(ch in "aeiou" for ch in domain_no_port.lower())
        vowel_ratio   = vowels / d_len
        consonant_cluster_max = float(_longest_consonant_run(domain_no_port))

        # ── extra structural ─────────────────────────────────────────────────
        url_depth   = float(len([s for s in path.split("/") if s]))
        has_redirect = float("http://" in path.lower() or "https://" in path.lower())
        tld_length  = float(len(tld))
        domain_digit_ratio = num_digits_in_domain / d_len
        num_params  = float(len(query.split("&")) if query else 0)

        vec = np.array([
            url_length, domain_length, path_length, query_length,
            num_dots, num_hyphens, num_slashes, num_at_symbols,
            num_special_chars, num_digits_in_domain, num_subdomains,
            domain_entropy,
            has_https, has_ip_address, has_port, has_double_slash,
            tld_is_suspicious,                         # has_at_symbol removed
            domain_age_days, domain_in_tranco,
            digit_ratio, vowel_ratio, consonant_cluster_max,
            url_depth, has_redirect, tld_length, num_params,  # domain_digit_ratio removed
        ], dtype=np.float32)

        assert len(vec) == config.NUM_FEATURES
        return vec


# ── Quick smoke test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    extractor = URLFeatureExtractor()
    test_urls = [
        "http://paypa1.com/login/secure",
        "https://google.com/",
        "http://192.168.1.1/admin",
        "http://secure-paypal.verification-login.tk/account?user=admin&pass=1",
    ]
    for url in test_urls:
        vec = extractor.extract(url)
        print(f"\n{url}")
        for name, val in zip(URLFeatureExtractor.FEATURE_NAMES, vec):
            print(f"  {name:<28} {val:.4f}")
