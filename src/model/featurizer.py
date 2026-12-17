"""URL strings → model inputs (char ids + raw lexical features)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

import config
from src.data.feature_extractor import URLFeatureExtractor
from src.data.fetch_tranco import load_tranco_domains
from src.model.encoding import encode_batch


class Featurizer:
    def __init__(self, tranco_domains: set[str] | None = None):
        self.extractor = URLFeatureExtractor(tranco_domains=tranco_domains or set())

    @classmethod
    def from_config(cls, tranco_path: Path = config.TRANCO_PATH) -> "Featurizer":
        domains = load_tranco_domains(tranco_path) if Path(tranco_path).exists() else set()
        return cls(domains)

    @property
    def has_reputation(self) -> bool:
        return bool(self.extractor.tranco_domains)

    def __call__(self, urls: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        ids = torch.from_numpy(encode_batch(urls))
        raw = torch.from_numpy(np.ascontiguousarray(self.extractor.extract_batch(urls)))
        return ids, raw
