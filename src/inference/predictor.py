"""
Production predictor: URL strings in, verdicts out.

Loads the two model bundles once, featurises URLs exactly as in training
(same canonicaliser, same extractor, scaler inside the model), applies the
calibrated Stage 1 threshold, and explains each malicious verdict with the
lexical features that pushed the score up most (gradient × input on the
feature branch).
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import config
from src.data.feature_extractor import FEATURE_NAMES, canonicalize
from src.model.bundle import load_bundle
from src.model.featurizer import Featurizer

log = logging.getLogger("predictor")

_HUMAN = {
    "url_length": "long URL", "host_length": "long hostname", "path_length": "long path",
    "query_length": "long query string", "num_dots": "many dots", "num_hyphens_host": "hyphens in hostname",
    "num_slashes": "deep path", "num_at_symbols": "'@' in URL", "num_special_chars": "many special characters",
    "num_digits_host": "digits in hostname", "num_digits_url": "many digits", "num_subdomains": "many subdomains",
    "num_params": "many query parameters", "num_percent_encoded": "percent-encoded characters",
    "num_sensitive_words": "sensitive words (login, verify, account…)", "url_depth": "deep path",
    "tld_length": "unusual TLD length", "consonant_cluster_max": "random-looking hostname",
    "host_entropy": "high-entropy hostname", "path_entropy": "high-entropy path",
    "digit_ratio_host": "digit-heavy hostname", "vowel_ratio_host": "unusual vowel ratio",
    "has_ip_address": "raw IP address as host", "has_port": "explicit port", "has_double_slash": "'//' inside path",
    "has_redirect": "embedded redirect URL", "tld_is_suspicious": "suspicious TLD", "has_shortener": "URL shortener",
    "has_exec_extension": "executable / archive download", "domain_in_tranco": "domain not in Tranco top-1M",
}


def risk_level(p: float, threshold: float) -> str:
    if p < threshold:
        return "LOW"
    span = 1 - threshold
    if p < threshold + span / 3:
        return "MEDIUM"
    if p < threshold + 2 * span / 3:
        return "HIGH"
    return "CRITICAL"


@dataclass
class Verdict:
    url: str
    canonical_url: str
    verdict: str
    malicious_probability: float
    threshold: float
    risk_level: str
    subclass: str | None
    subclass_confidence: float | None
    subclass_probabilities: dict[str, float] | None
    signals: list[dict]

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class PhishingDetector:
    def __init__(self, artifacts_dir: Path = config.ARTIFACTS_DIR, device: str | None = None,
                 featurizer: Featurizer | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.stage1, self.meta1 = load_bundle(Path(artifacts_dir) / "stage1.pt", self.device)
        self.stage2, self.meta2 = load_bundle(Path(artifacts_dir) / "stage2.pt", self.device)
        self.threshold = float(self.meta1["threshold"])
        self.class_names = list(self.meta2["class_names"])
        self.featurizer = featurizer or Featurizer.from_config()
        if not self.featurizer.has_reputation:
            log.warning("Tranco list missing: domain_in_tranco=0 for every URL; scores will skew malicious")
        self._lock = threading.Lock()   # torch modules are not re-entrant across threads for autograd

    # ------------------------------------------------------------------
    def info(self) -> dict:
        return {
            "stage1": {k: self.meta1[k] for k in ("created", "schema_hash", "threshold", "metrics")},
            "stage2": {k: self.meta2[k] for k in ("created", "schema_hash", "class_names", "metrics")},
            "device": str(self.device),
            "reputation_list_loaded": self.featurizer.has_reputation,
            "num_features": len(FEATURE_NAMES),
        }

    @property
    def reference(self) -> dict | None:
        return self.meta1.get("reference")

    def featurize(self, urls: list[str]):
        return self.featurizer(urls)

    def score(self, urls: list[str], explain: bool = True) -> tuple[list[Verdict], np.ndarray, np.ndarray]:
        """Returns verdicts plus raw features and Stage 1 probabilities (for drift monitoring)."""
        ids, raw = self.featurize(urls)
        with self._lock:
            p1 = self.stage1.predict_proba(ids, raw)
            mal = np.flatnonzero(p1 >= self.threshold)
            p2 = self.stage2.predict_proba(ids[mal], raw[mal]) if len(mal) else np.zeros((0, 3))
            contrib = self._contributions(ids[mal], raw[mal]) if explain and len(mal) else None

        out: list[Verdict] = []
        pos = {int(i): k for k, i in enumerate(mal)}
        for i, url in enumerate(urls):
            p = float(p1[i])
            sub = conf = probs = None
            signals: list[dict] = []
            if i in pos:
                row = p2[pos[i]]
                top = int(row.argmax())
                conf = float(row[top])
                sub = self.class_names[top] if conf >= config.STAGE2_MIN_CONFIDENCE else "unknown"
                probs = {n: round(float(v), 4) for n, v in zip(self.class_names, row)}
                if contrib is not None:
                    signals = self._top_signals(contrib[pos[i]], raw[i].numpy())
            out.append(Verdict(
                url=url, canonical_url=canonicalize(url),
                verdict="MALICIOUS" if p >= self.threshold else "BENIGN",
                malicious_probability=round(p, 4), threshold=round(self.threshold, 4),
                risk_level=risk_level(p, self.threshold), subclass=sub,
                subclass_confidence=None if conf is None else round(conf, 4),
                subclass_probabilities=probs, signals=signals,
            ))
        return out, raw.numpy(), p1

    # ------------------------------------------------------------------
    def _contributions(self, ids: torch.Tensor, raw: torch.Tensor) -> np.ndarray:
        m = self.stage1
        ids, raw = ids.to(self.device), raw.to(self.device)
        with torch.no_grad():
            hc = m.char(ids)
            z = m.scaler(raw)
        z = z.clone().requires_grad_(True)
        logit = m.forward_from(hc, z)
        (g,) = torch.autograd.grad(logit.sum(), z)
        return (g * z).detach().cpu().numpy()

    @staticmethod
    def _top_signals(contrib: np.ndarray, raw: np.ndarray, k: int = 3) -> list[dict]:
        order = np.argsort(-contrib)
        out = []
        for j in order[:k]:
            if contrib[j] <= 0:
                break
            name = FEATURE_NAMES[j]
            out.append({"feature": name, "value": round(float(raw[j]), 3),
                        "description": _HUMAN.get(name, name), "contribution": round(float(contrib[j]), 4)})
        return out
