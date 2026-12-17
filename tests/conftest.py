import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.feature_extractor import NUM_FEATURES  # noqa: E402
from src.model.bundle import reference_stats, save_bundle  # noqa: E402
from src.model.networks import HybridDefender  # noqa: E402


@pytest.fixture(scope="session")
def tiny_artifacts(tmp_path_factory) -> Path:
    """Untrained but structurally real model bundles, so tests never need trained weights."""
    torch.manual_seed(0)
    out = tmp_path_factory.mktemp("artifacts")
    raw = np.abs(np.random.default_rng(0).normal(size=(500, NUM_FEATURES))).astype(np.float32) * 5
    m1 = HybridDefender(NUM_FEATURES, 1, hidden=(16,))
    m1.scaler.fit(raw)
    m2 = HybridDefender(NUM_FEATURES, 3, hidden=(16,))
    m2.scaler.fit(raw)
    ref = reference_stats(raw, np.random.default_rng(1).uniform(size=500))
    save_bundle(out / "stage1.pt", m1, stage=1, hidden=(16,), threshold=0.0,  # everything "malicious"
                class_names=["benign", "malicious"], metrics={}, reference=ref)
    save_bundle(out / "stage2.pt", m2, stage=2, hidden=(16,), threshold=None,
                class_names=["phishing", "defacement", "malware"], metrics={})
    return out
