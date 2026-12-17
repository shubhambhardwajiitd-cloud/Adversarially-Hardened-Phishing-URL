"""
feature_extractor.py — v2

Turns a raw URL string into a fixed-length float32 feature vector.

Why v2 exists
-------------
v1 ran ``urlparse`` on the raw string. About 70% of the Kaggle URLs have no
scheme (``example.com/page``), and for those ``urlparse`` returns an empty
netloc and puts the whole URL into ``path``. Every host feature (length,
entropy, subdomains, TLD, Tranco membership) was 0 for most of the data, and
because scheme presence is wildly different per class in the dataset (8% of
benign vs 100% of defacement URLs), the model partly learned "has a scheme".

v2 canonicalises every URL first: lowercase host, strip scheme, strip a
leading ``www.``, then parse. Every feature is computed on that canonical
form, so ``http://www.x.com/a`` and ``x.com/a`` give identical vectors.

Each feature carries a ``FeatureSpec`` describing what an attacker can
change and which values are physically possible. The adversarial code uses
it to keep perturbed vectors realisable (non-negative integer counts, 0/1
booleans, ratios in [0, 1], reputation the attacker can't buy).
"""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402

try:
    import tldextract

    # Offline: use the public-suffix snapshot bundled with the package so
    # results are deterministic and the API never blocks on the network.
    _TLD = tldextract.TLDExtract(suffix_list_urls=())
except ImportError:  # pragma: no cover - tldextract is a hard requirement
    _TLD = None


# ─────────────────────────────────────────────────────────────────────────────
# Feature schema
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str            # "int" | "bool" | "ratio" | "float"
    mutable: bool = True # can an attacker change it by editing the URL?
    upper: float | None = None  # hard upper bound in raw units (None = none)


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    # lengths
    FeatureSpec("url_length", "int"),
    FeatureSpec("host_length", "int"),
    FeatureSpec("path_length", "int"),
    FeatureSpec("query_length", "int"),
    # counts
    FeatureSpec("num_dots", "int"),
    FeatureSpec("num_hyphens_host", "int"),
    FeatureSpec("num_slashes", "int"),
    FeatureSpec("num_at_symbols", "int"),
    FeatureSpec("num_special_chars", "int"),
    FeatureSpec("num_digits_host", "int"),
    FeatureSpec("num_digits_url", "int"),
    FeatureSpec("num_subdomains", "int"),
    FeatureSpec("num_params", "int"),
    FeatureSpec("num_percent_encoded", "int"),
    FeatureSpec("num_sensitive_words", "int"),
    FeatureSpec("url_depth", "int"),
    FeatureSpec("tld_length", "int"),
    FeatureSpec("consonant_cluster_max", "int"),
    # entropy
    FeatureSpec("host_entropy", "float"),
    FeatureSpec("path_entropy", "float"),
    # ratios
    FeatureSpec("digit_ratio_host", "ratio", upper=1.0),
    FeatureSpec("vowel_ratio_host", "ratio", upper=1.0),
    # booleans
    FeatureSpec("has_ip_address", "bool", upper=1.0),
    FeatureSpec("has_port", "bool", upper=1.0),
    FeatureSpec("has_double_slash", "bool", upper=1.0),
    FeatureSpec("has_redirect", "bool", upper=1.0),
    FeatureSpec("tld_is_suspicious", "bool", upper=1.0),
    FeatureSpec("has_shortener", "bool", upper=1.0),
    FeatureSpec("has_exec_extension", "bool", upper=1.0),
    # reputation — an attacker cannot put their domain into the Tranco top 1M
    FeatureSpec("domain_in_tranco", "bool", mutable=False, upper=1.0),
)

FEATURE_NAMES: list[str] = [s.name for s in FEATURE_SPECS]
NUM_FEATURES: int = len(FEATURE_SPECS)
FEATURE_INDEX: dict[str, int] = {n: i for i, n in enumerate(FEATURE_NAMES)}

SENSITIVE_WORDS = (
    "login", "signin", "logon", "secure", "account", "update", "verify",
    "verification", "banking", "confirm", "password", "webscr", "ebayisapi",
    "paypal", "wallet", "suspend", "unlock", "billing", "invoice", "free",
)
SHORTENERS = frozenset({
    "bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "bitly.com", "cutt.ly", "rb.gy", "shorturl.at", "tiny.cc",
    "rebrand.ly", "v.gd", "s.id", "lnkd.in",
})
EXEC_EXTENSIONS = (
    ".exe", ".scr", ".bat", ".cmd", ".msi", ".apk", ".jar", ".bin", ".dll",
    ".vbs", ".ps1", ".sh", ".zip", ".rar", ".7z", ".doc", ".xls",
)
_SPECIAL = "!$%&?=~+*,;"
_IP_RE = re.compile(r"^(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)$")
_HEX_IP_RE = re.compile(r"^0x[0-9a-f]+$")
_PCT_RE = re.compile(r"%[0-9a-fA-F]{2}")
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
_VOWELS = frozenset("aeiou")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def canonicalize(url: str) -> str:
    """Strip scheme, a leading ``www.`` and surrounding whitespace; lowercase the host.

    The path and query keep their case: case in paths can be meaningful and is
    attacker-controlled either way.
    """
    u = url.strip()
    u = _SCHEME_RE.sub("", u)
    # host is everything up to the first / ? or #
    cut = len(u)
    for ch in "/?#":
        i = u.find(ch)
        if i != -1:
            cut = min(cut, i)
    host, rest = u[:cut].lower(), u[cut:]
    if host.startswith("www."):
        host = host[4:]
    # RFC 3986 §6.2.2.2: %-encoded unreserved characters are equivalent to the
    # characters themselves ("%61dmin" == "admin"). Decoding them removes a
    # free evasion trick without changing what the URL points to.
    host = _UNRESERVED_PCT_RE.sub(_decode_pct, host)
    rest = _UNRESERVED_PCT_RE.sub(_decode_pct, rest)
    if rest == "/":          # "x.com/" and "x.com" are the same resource
        rest = ""
    return host + rest


_UNRESERVED_PCT_RE = re.compile(r"%(4[1-9A-Fa-f]|5[0-9Aa]|6[1-9A-Fa-f]|7[0-9Aa]|3[0-9]|2[Dd]|2[Ee]|5[Ff]|7[Ee])")


def _decode_pct(m: re.Match) -> str:
    return chr(int(m.group(1), 16))


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def _longest_consonant_run(s: str) -> int:
    best = cur = 0
    for ch in s:
        if ch.isalpha() and ch not in _VOWELS:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


@lru_cache(maxsize=200_000)
def _split_host(host: str) -> tuple[str, str, str]:
    """Return (subdomain, registered_domain, suffix) for a host without port."""
    if _TLD is not None:
        ext = _TLD(host)
        reg = f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain
        return ext.subdomain, reg, ext.suffix
    parts = host.split(".")
    if len(parts) < 2:
        return "", host, ""
    return ".".join(parts[:-2]), ".".join(parts[-2:]), parts[-1]


def registered_domain(url: str) -> str:
    """Registered domain of a URL (``a.b.example.co.uk/x`` → ``example.co.uk``).

    Used to group the train/val/test split so one site never spans splits.
    """
    canon = canonicalize(url)
    host = re.split(r"[/?#]", canon, maxsplit=1)[0]
    host = host.rsplit("@", 1)[-1].split(":")[0]
    return _split_host(host)[1] or host


# ─────────────────────────────────────────────────────────────────────────────
# Extractor
# ─────────────────────────────────────────────────────────────────────────────

class URLFeatureExtractor:
    FEATURE_NAMES = FEATURE_NAMES

    def __init__(self, tranco_domains: set[str] | None = None, **_ignored):
        # **_ignored keeps old call sites (use_whois=...) working.
        self.tranco_domains = tranco_domains or set()

    def extract(self, url: str) -> np.ndarray:
        """URL → float32 vector of length NUM_FEATURES. Never raises."""
        try:
            return self._extract(url)
        except Exception:
            return np.zeros(NUM_FEATURES, dtype=np.float32)

    def extract_batch(self, urls: list[str]) -> np.ndarray:
        if not urls:
            return np.zeros((0, NUM_FEATURES), dtype=np.float32)
        return np.stack([self.extract(u) for u in urls]).astype(np.float32)

    # ------------------------------------------------------------------

    def _extract(self, url: str) -> np.ndarray:
        canon = canonicalize(url)
        parts = urlsplit("http://" + canon)
        netloc = parts.netloc
        host = netloc.rsplit("@", 1)[-1]          # drop userinfo
        has_port = 0.0
        if ":" in host and not host.startswith("["):
            host, _, port = host.partition(":")
            has_port = float(port.isdigit())
        path, query = parts.path or "", parts.query or ""

        sub, reg, suffix = _split_host(host)
        is_ip = bool(_IP_RE.match(host) or _HEX_IP_RE.match(host))
        tld = f".{suffix.rsplit('.', 1)[-1]}" if suffix else ""
        lower = canon.lower()
        h_len = max(len(host), 1)
        digits_host = sum(ch.isdigit() for ch in host)
        last_seg = path.rsplit("/", 1)[-1].lower()

        f = {
            "url_length": len(canon),
            "host_length": len(host),
            "path_length": len(path),
            "query_length": len(query),
            "num_dots": canon.count("."),
            "num_hyphens_host": host.count("-"),
            "num_slashes": path.count("/"),
            "num_at_symbols": canon.count("@"),
            "num_special_chars": sum(canon.count(c) for c in _SPECIAL),
            "num_digits_host": digits_host,
            "num_digits_url": sum(ch.isdigit() for ch in canon),
            "num_subdomains": 0 if (is_ip or not sub) else len(sub.split(".")),
            "num_params": len([p for p in query.split("&") if p]) if query else 0,
            "num_percent_encoded": len(_PCT_RE.findall(canon)),
            "num_sensitive_words": sum(w in lower for w in SENSITIVE_WORDS),
            "url_depth": len([s for s in path.split("/") if s]),
            "tld_length": len(tld),
            "consonant_cluster_max": _longest_consonant_run(host),
            "host_entropy": _shannon_entropy(host),
            "path_entropy": _shannon_entropy(path + query),
            "digit_ratio_host": digits_host / h_len,
            "vowel_ratio_host": sum(ch in _VOWELS for ch in host) / h_len,
            "has_ip_address": float(is_ip),
            "has_port": has_port,
            "has_double_slash": float("//" in path),
            "has_redirect": float("http://" in lower[1:] or "https://" in lower[1:] or "%2f%2f" in lower),
            "tld_is_suspicious": float(tld in config.SUSPICIOUS_TLDS),
            "has_shortener": float(reg in SHORTENERS),
            "has_exec_extension": float(last_seg.endswith(EXEC_EXTENSIONS)),
            "domain_in_tranco": float(reg in self.tranco_domains or host in self.tranco_domains),
        }
        return np.fromiter((f[n] for n in FEATURE_NAMES), dtype=np.float32, count=NUM_FEATURES)


if __name__ == "__main__":
    ex = URLFeatureExtractor(tranco_domains={"google.com", "paypal.com"})
    for u in [
        "http://paypa1.com/login/secure",
        "https://www.google.com/",
        "google.com",
        "http://192.168.1.1:8080/admin",
        "secure-paypal.verification-login.tk/account?user=admin&pass=1",
        "https://mitsui-jyuku.mixh.jp/uploads/5913687ead.exe",
    ]:
        v = ex.extract(u)
        print(u)
        print("  ", {n: round(float(x), 3) for n, x in zip(FEATURE_NAMES, v) if x})
