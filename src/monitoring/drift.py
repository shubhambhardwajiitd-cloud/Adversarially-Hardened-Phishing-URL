"""
Live drift monitoring.

Keeps the last ``DRIFT_WINDOW`` scored URLs and compares them with the
reference distribution saved in the Stage 1 bundle (validation set) using the
Population Stability Index:

    PSI < 0.10  stable · 0.10–0.25  watch · > 0.25  retrain

Also tracks how confident the model is (mean |2p − 1|). A drop means the
traffic no longer looks like anything the model was trained on.
"""

from __future__ import annotations

import threading
from collections import deque

import numpy as np

import config
from src.data.feature_extractor import FEATURE_NAMES


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


class DriftMonitor:
    def __init__(self, reference: dict | None, window: int = config.DRIFT_WINDOW):
        self.reference = reference
        self._feats: deque[np.ndarray] = deque(maxlen=window)
        self._scores: deque[float] = deque(maxlen=window)
        self._lock = threading.Lock()
        self.total_seen = 0

    def observe(self, raw: np.ndarray, scores: np.ndarray) -> None:
        with self._lock:
            for row, s in zip(raw, scores):
                self._feats.append(np.asarray(row, dtype=np.float32))
                self._scores.append(float(s))
            self.total_seen += len(scores)

    def report(self) -> dict:
        with self._lock:
            n = len(self._scores)
            feats = np.stack(self._feats) if n else np.zeros((0, len(FEATURE_NAMES)))
            scores = np.array(self._scores)
        base = {"window_size": n, "total_seen": self.total_seen,
                "thresholds": {"warn": config.DRIFT_PSI_WARN, "alert": config.DRIFT_PSI_ALERT}}
        if self.reference is None:
            return {**base, "status": "unavailable", "reason": "model bundle has no reference statistics"}
        if n < config.DRIFT_MIN_SAMPLES:
            return {**base, "status": "insufficient_data", "min_samples": config.DRIFT_MIN_SAMPLES}

        per_feature = {}
        for j, name in enumerate(FEATURE_NAMES):
            ref = self.reference["features"][name]
            edges = np.asarray(ref["edges"])
            counts = np.bincount(np.searchsorted(edges, feats[:, j], side="right"), minlength=len(edges) + 1)
            per_feature[name] = round(psi(ref["props"], counts / counts.sum()), 4)
        s_ref = self.reference["score"]
        s_counts = np.bincount(np.searchsorted(np.asarray(s_ref["edges"]), scores, side="right"),
                               minlength=len(s_ref["edges"]) + 1)
        score_psi = psi(s_ref["props"], s_counts / s_counts.sum())
        confidence = float(np.mean(np.abs(2 * scores - 1)))
        worst = max(per_feature.values())
        status = "stable"
        if max(worst, score_psi) > config.DRIFT_PSI_ALERT or confidence < config.DRIFT_CONFIDENCE_THRESHOLD - 0.2:
            status = "alert"
        elif max(worst, score_psi) > config.DRIFT_PSI_WARN or confidence < config.DRIFT_CONFIDENCE_THRESHOLD:
            status = "warn"
        top = sorted(per_feature.items(), key=lambda kv: -kv[1])[:5]
        return {**base, "status": status, "score_psi": round(score_psi, 4),
                "mean_confidence": round(confidence, 4), "malicious_rate": round(float(np.mean(scores >= 0.5)), 4),
                "top_drifting_features": dict(top), "feature_psi": per_feature}
