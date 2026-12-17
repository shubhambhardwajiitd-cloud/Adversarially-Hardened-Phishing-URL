"""
FastAPI inference service.

    uvicorn src.api.main:app --host 0.0.0.0 --port 8000

Endpoints
---------
GET  /health                liveness (process is up)
GET  /ready                 readiness (models loaded)
POST /v1/score              score one URL
POST /v1/score/batch        score up to MAX_BATCH_SIZE URLs
GET  /v1/model              model metadata, threshold and test metrics
GET  /v1/monitor/drift      live drift report (PSI vs training reference)

Environment
-----------
PHISH_API_KEY        if set, every /v1 call needs header ``X-API-Key``
PHISH_ARTIFACTS_DIR  model bundle directory (default ./artifacts)
PHISH_CORS_ORIGINS   comma-separated allowed origins (default: none)
PHISH_RATE_LIMIT     requests per minute per client (default 600, 0 = off)
"""

from __future__ import annotations

import logging
import os
import secrets
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from src.inference.predictor import PhishingDetector  # noqa: E402
from src.monitoring.drift import DriftMonitor  # noqa: E402

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
log = logging.getLogger("api")

ARTIFACTS_DIR = Path(os.getenv("PHISH_ARTIFACTS_DIR", str(config.ARTIFACTS_DIR)))
RATE_LIMIT = int(os.getenv("PHISH_RATE_LIMIT", "600"))
CORS_ORIGINS = [o.strip() for o in os.getenv("PHISH_CORS_ORIGINS", "").split(",") if o.strip()]


class State:
    detector: PhishingDetector | None = None
    monitor: DriftMonitor | None = None
    load_error: str | None = None
    started: float = time.time()


state = State()


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        state.detector = PhishingDetector(ARTIFACTS_DIR)
        state.monitor = DriftMonitor(state.detector.reference)
        log.info("models loaded from %s on %s (threshold %.2f)",
                 ARTIFACTS_DIR, state.detector.device, state.detector.threshold)
    except Exception as exc:  # stay up so /health and /ready can report it
        state.load_error = f"{type(exc).__name__}: {exc}"
        log.exception("model load failed")
    yield


app = FastAPI(
    title="Adversarially Hardened Phishing URL Detector",
    version="2.0.0",
    description="Two-stage URL classifier (benign/malicious → phishing/defacement/malware) "
                "hardened against URL-editing evasion attacks.",
    lifespan=lifespan,
)
if CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "X-API-Key"])


# ── middleware: request id + timing + access log ──────────────────────────────
@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-Ms"] = f"{ms:.1f}"
    log.info("%s %s %s %d %.1fms", rid, request.method, request.url.path, response.status_code, ms)
    return response


# ── auth + rate limit ─────────────────────────────────────────────────────────
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_hits: dict[str, deque] = defaultdict(deque)
_hits_lock = threading.Lock()


def guard(request: Request, api_key: str | None = Security(_api_key_header)) -> None:
    expected = os.getenv("PHISH_API_KEY") or config.API_KEY
    if expected and not (api_key and secrets.compare_digest(api_key, expected)):
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")
    if RATE_LIMIT > 0:
        client = api_key or (request.client.host if request.client else "unknown")
        now = time.monotonic()
        with _hits_lock:
            q = _hits[client]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= RATE_LIMIT:
                raise HTTPException(status_code=429, detail="rate limit exceeded", headers={"Retry-After": "60"})
            q.append(now)


def detector() -> PhishingDetector:
    if state.detector is None:
        raise HTTPException(status_code=503, detail=f"model not loaded: {state.load_error or 'starting'}")
    return state.detector


# ── schemas ───────────────────────────────────────────────────────────────────
def _check_url(u: str) -> str:
    u = u.strip()
    if not u:
        raise ValueError("url is empty")
    if any(c in u for c in "\r\n\t\x00"):
        raise ValueError("url contains control characters")
    return u


class URLRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=config.MAX_URL_LENGTH, examples=["http://secure-paypa1.com.verify-login.tk/account"])
    explain: bool = True

    @field_validator("url")
    @classmethod
    def _url(cls, v: str) -> str:
        return _check_url(v)


class BatchRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=config.MAX_BATCH_SIZE)
    explain: bool = False

    @field_validator("urls")
    @classmethod
    def _urls(cls, v: list[str]) -> list[str]:
        for u in v:
            if len(u) > config.MAX_URL_LENGTH:
                raise ValueError(f"url longer than {config.MAX_URL_LENGTH} characters")
        return [_check_url(u) for u in v]


class Signal(BaseModel):
    feature: str
    value: float
    description: str
    contribution: float


class ScoreResponse(BaseModel):
    url: str
    canonical_url: str
    verdict: str
    malicious_probability: float
    threshold: float
    risk_level: str
    subclass: str | None
    subclass_confidence: float | None
    subclass_probabilities: dict[str, float] | None
    signals: list[Signal]


class BatchResponse(BaseModel):
    results: list[ScoreResponse]
    malicious_count: int


# ── routes ────────────────────────────────────────────────────────────────────
@app.get("/health", tags=["ops"])
def health():
    return {"status": "ok", "uptime_s": round(time.time() - state.started, 1)}


@app.get("/ready", tags=["ops"])
def ready():
    if state.detector is None:
        return JSONResponse(status_code=503, content={"ready": False, "error": state.load_error})
    return {"ready": True, "reputation_list_loaded": state.detector.featurizer.has_reputation}


def _score(urls: list[str], explain: bool, det: PhishingDetector):
    verdicts, raw, p1 = det.score(urls, explain=explain)
    if state.monitor is not None:
        state.monitor.observe(raw, p1)
    return [v.to_dict() for v in verdicts]


@app.post("/v1/score", response_model=ScoreResponse, tags=["scoring"], dependencies=[Depends(guard)])
def score(req: URLRequest, det: PhishingDetector = Depends(detector)):
    return _score([req.url], req.explain, det)[0]


@app.post("/v1/score/batch", response_model=BatchResponse, tags=["scoring"], dependencies=[Depends(guard)])
def score_batch(req: BatchRequest, det: PhishingDetector = Depends(detector)):
    results = _score(req.urls, req.explain, det)
    return {"results": results, "malicious_count": sum(r["verdict"] == "MALICIOUS" for r in results)}


@app.get("/v1/model", tags=["model"], dependencies=[Depends(guard)])
def model_info(det: PhishingDetector = Depends(detector)):
    return det.info()


@app.get("/v1/monitor/drift", tags=["model"], dependencies=[Depends(guard)])
def drift(_: PhishingDetector = Depends(detector)):
    return state.monitor.report()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host=config.API_HOST, port=config.API_PORT)
