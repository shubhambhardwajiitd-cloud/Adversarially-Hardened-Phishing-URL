"""
Function-preserving URL mutations: the attacker's action space.

Every operator returns a URL that an attacker could actually deploy while
keeping the attack working, or ``None`` when it doesn't apply. Attacks are
therefore *realisable by construction*: features are recomputed from the
mutated string, never perturbed directly.

Threat model per class
----------------------
* phishing / malware: the attacker owns the domain, so host edits (new
  subdomain, different TLD, cleaner registered name) and path/query edits are
  allowed.
* defacement: the host is the victim's site and cannot change; only the
  path/query of the planted page can.
"""

from __future__ import annotations

import random
import re

from src.data.feature_extractor import EXEC_EXTENSIONS, _split_host, canonicalize

SUBDOMAIN_WORDS = (
    "secure", "login", "account", "mail", "cdn", "static", "app", "my", "portal",
    "support", "help", "web", "m", "shop", "news", "blog", "docs", "api", "auth", "home",
)
TLDS = ("com", "net", "org", "info", "co", "io", "online", "site", "de", "uk")
BENIGN_SEGMENTS = (
    "index.html", "home", "about", "en", "products", "blog", "news", "docs",
    "category/item", "page/2", "search", "contact", "images", "assets", "wiki",
)
BENIGN_PARAMS = (
    "ref=home", "lang=en", "id=123", "utm_source=newsletter", "page=2", "sort=asc",
    "q=shoes", "v=2", "tab=overview", "s=1",
)
NEUTRAL_RENAMES = {
    "login": "portal", "signin": "start", "logon": "start", "secure": "site",
    "account": "profile", "update": "info", "verify": "check", "verification": "review",
    "banking": "services", "confirm": "ok", "password": "pass", "webscr": "cmd",
    "paypal": "pp", "wallet": "w", "suspend": "status", "unlock": "open",
    "billing": "plan", "invoice": "doc", "free": "offer", "ebayisapi": "isapi",
}
SAFE_DOWNLOAD_EXT = (".zip", ".pdf", ".doc")


def _split(canon: str) -> tuple[str, str, str]:
    """canonical URL → (host, path, query-with-?) — fragment dropped."""
    m = re.match(r"^([^/?#]*)([^?#]*)(\?[^#]*)?", canon)
    return m.group(1), m.group(2) or "", m.group(3) or ""


def _join(host: str, path: str, query: str) -> str:
    return host + path + query


# ── host operators ────────────────────────────────────────────────────────────

def add_subdomain(host, path, query, rng):
    return _join(f"{rng.choice(SUBDOMAIN_WORDS)}.{host}", path, query)


def remove_subdomain(host, path, query, rng):
    sub, reg, _ = _split_host(host.split(":")[0])
    if not sub:
        return None
    labels = sub.split(".")
    return _join(".".join(labels[1:] + [reg]) if len(labels) > 1 else reg, path, query)


def swap_tld(host, path, query, rng):
    h = host.split(":")[0]
    sub, reg, suffix = _split_host(h)
    if not suffix:
        return None
    name = reg[: -len(suffix) - 1]
    new = rng.choice([t for t in TLDS if t != suffix])
    return _join(".".join([p for p in (sub, f"{name}.{new}") if p]), path, query)


def clean_domain_name(host, path, query, rng):
    """Register a cleaner-looking name: drop hyphens and digits from the domain label."""
    h = host.split(":")[0]
    sub, reg, suffix = _split_host(h)
    if not suffix:
        return None
    name = reg[: -len(suffix) - 1]
    cleaned = re.sub(r"[-0-9]", "", name)
    if cleaned == name or len(cleaned) < 3:
        return None
    return _join(".".join([p for p in (sub, f"{cleaned}.{suffix}") if p]), path, query)


# ── path / query operators ───────────────────────────────────────────────────

def append_segment(host, path, query, rng):
    seg = rng.choice(BENIGN_SEGMENTS)
    base = path.rstrip("/")
    last = base.rsplit("/", 1)[-1] if base else ""
    if last.lower().endswith(EXEC_EXTENSIONS) or "." in last:   # keep the payload file last
        head = base.rsplit("/", 1)[0] if "/" in base else ""
        return _join(host, f"{head}/{seg.split('.')[0]}/{last}", query)
    return _join(host, f"{base}/{seg}", query)


def add_query_param(host, path, query, rng):
    p = rng.choice(BENIGN_PARAMS)
    return _join(host, path or "/", f"{query}&{p}" if query else f"?{p}")


def drop_query(host, path, query, rng):
    return _join(host, path, "") if query else None


def rename_sensitive(host, path, query, rng):
    tail = path + query
    hits = [w for w in NEUTRAL_RENAMES if w in tail.lower()]
    if not hits:
        return None
    w = rng.choice(hits)
    new_tail = re.sub(re.escape(w), NEUTRAL_RENAMES[w], tail, count=1, flags=re.IGNORECASE)
    return host + new_tail


def drop_directory(host, path, query, rng):
    segs = [s for s in path.split("/") if s]
    if len(segs) < 2:
        return None
    i = rng.randrange(len(segs) - 1)  # never drop the final resource
    return _join(host, "/" + "/".join(segs[:i] + segs[i + 1:]), query)


def percent_encode_char(host, path, query, rng):
    idx = [i for i, c in enumerate(path) if c.isalpha()]
    if not idx:
        return None
    i = rng.choice(idx)
    return _join(host, path[:i] + f"%{ord(path[i]):02X}" + path[i + 1:], query)


def rename_payload(host, path, query, rng):
    """Malware: deliver the binary inside an archive / document instead."""
    low = path.lower()
    for ext in EXEC_EXTENSIONS:
        if low.endswith(ext) and ext not in SAFE_DOWNLOAD_EXT:
            return _join(host, path[: -len(ext)] + rng.choice(SAFE_DOWNLOAD_EXT), query)
    return None


HOST_OPS = (add_subdomain, remove_subdomain, swap_tld, clean_domain_name)
PATH_OPS = (append_segment, add_query_param, drop_query, rename_sensitive,
            drop_directory, percent_encode_char, rename_payload)
ALL_OPS = HOST_OPS + PATH_OPS
OP_NAMES = [op.__name__ for op in ALL_OPS]

# stage-2 class ids: 0 phishing, 1 defacement, 2 malware
ALLOWED_OPS: dict[int, tuple[int, ...]] = {
    0: tuple(range(len(ALL_OPS))),
    1: tuple(range(len(HOST_OPS), len(ALL_OPS))),     # victim host is fixed
    2: tuple(range(len(ALL_OPS))),
}


def apply_op(url: str, op_index: int, rng: random.Random) -> str | None:
    canon = canonicalize(url)
    host, path, query = _split(canon)
    if not host:
        return None
    try:
        out = ALL_OPS[op_index](host, path, query, rng)
    except Exception:
        return None
    # an edit that normalises back to the same URL changes nothing
    return out if out and canonicalize(out) != canon else None
