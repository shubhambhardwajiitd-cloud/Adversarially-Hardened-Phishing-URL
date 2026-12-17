"""
Model bundle: one file per stage holding weights, the in-model scaler,
the calibrated threshold, the feature schema and drift-reference statistics.

Loading checks the feature schema, so a model can't silently be served with
a feature extractor it wasn't trained on.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

import numpy as np
import torch

from src.data.feature_extractor import FEATURE_NAMES
from src.model.networks import HybridDefender

BUNDLE_VERSION = 2


def schema_hash(names: list[str] = FEATURE_NAMES) -> str:
    return hashlib.sha256("|".join(names).encode()).hexdigest()[:16]


def reference_stats(raw: np.ndarray, scores: np.ndarray, n_bins: int = 10) -> dict:
    """Quantile bins + proportions per feature and for the model score (for PSI)."""
    feats = {}
    for j, name in enumerate(FEATURE_NAMES):
        edges = np.unique(np.quantile(raw[:, j], np.linspace(0, 1, n_bins + 1))[1:-1])
        counts = np.bincount(np.searchsorted(edges, raw[:, j], side="right"), minlength=len(edges) + 1)
        feats[name] = {"edges": edges.tolist(), "props": (counts / counts.sum()).tolist()}
    s_edges = np.linspace(0, 1, n_bins + 1)[1:-1]
    s_counts = np.bincount(np.searchsorted(s_edges, scores, side="right"), minlength=n_bins)
    return {"features": feats, "score": {"edges": s_edges.tolist(), "props": (s_counts / s_counts.sum()).tolist()}}


def save_bundle(path: Path, model: HybridDefender, *, stage: int, hidden, threshold: float | None,
                class_names: list[str], metrics: dict, reference: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "bundle_version": BUNDLE_VERSION,
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "stage": stage,
        "num_features": model.num_features,
        "num_outputs": model.num_outputs,
        "hidden": list(hidden),
        "feature_names": list(FEATURE_NAMES),
        "schema_hash": schema_hash(),
        "threshold": threshold,
        "class_names": class_names,
        "metrics": metrics,
        "reference": reference,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }, path)


def load_bundle(path: Path, device: torch.device | str = "cpu") -> tuple[HybridDefender, dict]:
    b = torch.load(path, map_location=device, weights_only=True)
    if b.get("bundle_version") != BUNDLE_VERSION:
        raise ValueError(f"{path.name}: bundle version {b.get('bundle_version')} != {BUNDLE_VERSION}")
    if b["schema_hash"] != schema_hash():
        raise ValueError(f"{path.name}: feature schema mismatch — retrain or use the matching extractor")
    model = HybridDefender(b["num_features"], b["num_outputs"], hidden=tuple(b["hidden"]))
    model.load_state_dict(b["state_dict"])
    model.to(device).eval()
    meta = {k: v for k, v in b.items() if k != "state_dict"}
    return model, meta
