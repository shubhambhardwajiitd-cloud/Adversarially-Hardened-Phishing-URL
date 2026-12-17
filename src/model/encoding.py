"""Character encoding for the URL branch of the defender."""

from __future__ import annotations

import numpy as np

from src.data.feature_extractor import canonicalize

MAX_LEN = 200
PAD, OOV = 0, 1
# printable ASCII 32..126 → ids 2..96
VOCAB_SIZE = 97


def encode(url: str, max_len: int = MAX_LEN) -> np.ndarray:
    """Canonical URL → uint8 ids, right-padded with PAD to ``max_len``."""
    s = canonicalize(url)[:max_len]
    out = np.zeros(max_len, dtype=np.uint8)
    for i, ch in enumerate(s):
        o = ord(ch)
        out[i] = o - 30 if 32 <= o <= 126 else OOV
    return out


def encode_batch(urls: list[str], max_len: int = MAX_LEN) -> np.ndarray:
    if not urls:
        return np.zeros((0, max_len), dtype=np.uint8)
    return np.stack([encode(u, max_len) for u in urls])
