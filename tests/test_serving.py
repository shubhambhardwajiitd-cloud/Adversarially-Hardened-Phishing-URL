import importlib

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src.data.feature_extractor import NUM_FEATURES
from src.model import bundle as bundle_mod
from src.model.bundle import load_bundle
from src.monitoring.drift import DriftMonitor, psi


# ── bundle ────────────────────────────────────────────────────────────────────

def test_bundle_roundtrip(tiny_artifacts):
    m, meta = load_bundle(tiny_artifacts / "stage1.pt")
    assert meta["stage"] == 1 and meta["threshold"] == 0.0
    assert m.num_outputs == 1 and torch.all(m.scaler.std > 0)


def test_bundle_rejects_schema_mismatch(tiny_artifacts, monkeypatch):
    monkeypatch.setattr(bundle_mod, "schema_hash", lambda names=None: "different")
    with pytest.raises(ValueError, match="schema"):
        bundle_mod.load_bundle(tiny_artifacts / "stage1.pt")


# ── drift ─────────────────────────────────────────────────────────────────────

def test_psi_zero_for_identical_and_large_for_shift():
    p = np.array([0.25, 0.25, 0.25, 0.25])
    assert psi(p, p) == pytest.approx(0, abs=1e-9)
    assert psi(p, np.array([0.7, 0.1, 0.1, 0.1])) > 0.25


def test_drift_monitor_states(tiny_artifacts):
    _, meta = load_bundle(tiny_artifacts / "stage1.pt")
    mon = DriftMonitor(meta["reference"], window=1000)
    assert mon.report()["status"] == "insufficient_data"
    rng = np.random.default_rng(0)
    n = 400
    raw = np.abs(rng.normal(size=(n, NUM_FEATURES))).astype(np.float32) * 5
    mon.observe(raw, rng.uniform(size=n))
    assert mon.report()["status"] in ("stable", "warn")
    mon.observe(raw * 0 + 1000, np.full(n, 0.5))   # wildly shifted traffic
    assert mon.report()["status"] == "alert"


# ── API ───────────────────────────────────────────────────────────────────────

@pytest.fixture()
def client(tiny_artifacts, monkeypatch):
    monkeypatch.setenv("PHISH_ARTIFACTS_DIR", str(tiny_artifacts))
    monkeypatch.setenv("PHISH_RATE_LIMIT", "0")
    monkeypatch.delenv("PHISH_API_KEY", raising=False)
    import src.api.main as api
    api = importlib.reload(api)
    api.config.API_KEY = None
    with TestClient(api.app) as c:
        yield c, api


def test_health_and_ready(client):
    c, _ = client
    assert c.get("/health").json()["status"] == "ok"
    r = c.get("/ready")
    assert r.status_code == 200 and r.json()["ready"] is True


def test_score_single(client):
    c, _ = client
    r = c.post("/v1/score", json={"url": "http://secure-login.paypal-verify.tk/account"})
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "MALICIOUS"            # tiny bundle threshold is 0.0
    assert body["canonical_url"] == "secure-login.paypal-verify.tk/account"
    assert body["subclass"] in ("phishing", "defacement", "malware", "unknown")
    assert abs(sum(body["subclass_probabilities"].values()) - 1) < 1e-3
    assert r.headers["X-Request-ID"]


def test_score_batch_and_limits(client):
    c, api = client
    r = c.post("/v1/score/batch", json={"urls": ["google.com", "x.tk/login"]})
    assert r.status_code == 200 and len(r.json()["results"]) == 2
    assert c.post("/v1/score/batch", json={"urls": []}).status_code == 422
    too_many = ["a.com"] * (api.config.MAX_BATCH_SIZE + 1)
    assert c.post("/v1/score/batch", json={"urls": too_many}).status_code == 422


@pytest.mark.parametrize("bad", ["", "   ", "a.com\nb.com", "x" * 3000])
def test_rejects_bad_urls(client, bad):
    c, _ = client
    assert c.post("/v1/score", json={"url": bad}).status_code == 422


def test_api_key_enforced(client, monkeypatch):
    c, _ = client
    monkeypatch.setenv("PHISH_API_KEY", "s3cret")
    assert c.post("/v1/score", json={"url": "a.com"}).status_code == 401
    assert c.post("/v1/score", json={"url": "a.com"}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/v1/score", json={"url": "a.com"}, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert c.get("/health").status_code == 200   # ops endpoints stay open


def test_model_and_drift_endpoints(client):
    c, _ = client
    info = c.get("/v1/model").json()
    assert info["num_features"] == NUM_FEATURES
    d = c.get("/v1/monitor/drift").json()
    assert d["status"] == "insufficient_data"


def test_not_ready_without_models(tmp_path, monkeypatch):
    monkeypatch.setenv("PHISH_ARTIFACTS_DIR", str(tmp_path))
    import src.api.main as api
    api = importlib.reload(api)
    with TestClient(api.app) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 503
        assert c.post("/v1/score", json={"url": "a.com"}).status_code == 503
