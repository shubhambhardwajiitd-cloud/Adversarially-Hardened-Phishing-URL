# src/api/main.py
"""
FastAPI inference server for Adversarially Hardened Phishing Detector.
Endpoints:
  POST /score        — score a single URL
  POST /score/batch  — score multiple URLs
  GET  /model/status — current model info
  GET  /model/history — training history for dashboard
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config
from src.data.feature_extractor import URLFeatureExtractor
from src.data.fetch_tranco import load_tranco_domains

# ── Model definitions (must match notebook exactly) ────────────────────────────
LEAKAGE_INDICES = [12, 18]
NUM_FEATURES_TRAIN = config.NUM_FEATURES - len(LEAKAGE_INDICES)

class Stage1Defender(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(NUM_FEATURES_TRAIN, config.STAGE1_HIDDEN_1),
            nn.ReLU(),
            nn.BatchNorm1d(config.STAGE1_HIDDEN_1),
            nn.Dropout(config.STAGE1_DROPOUT),
            nn.Linear(config.STAGE1_HIDDEN_1, config.STAGE1_HIDDEN_2),
            nn.ReLU(),
            nn.BatchNorm1d(config.STAGE1_HIDDEN_2),
            nn.Dropout(config.STAGE1_DROPOUT),
            nn.Linear(config.STAGE1_HIDDEN_2, config.STAGE1_HIDDEN_3),
            nn.ReLU(),
            nn.Linear(config.STAGE1_HIDDEN_3, 1)
        )
    def forward(self, x):
        return self.net(x)

class Stage2Defender(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.NUM_FEATURES, config.STAGE2_HIDDEN_1),
            nn.ReLU(),
            nn.BatchNorm1d(config.STAGE2_HIDDEN_1),
            nn.Dropout(config.STAGE2_DROPOUT),
            nn.Linear(config.STAGE2_HIDDEN_1, config.STAGE2_HIDDEN_2),
            nn.ReLU(),
            nn.BatchNorm1d(config.STAGE2_HIDDEN_2),
            nn.Dropout(config.STAGE2_DROPOUT),
            nn.Linear(config.STAGE2_HIDDEN_2, 3)
        )
    def forward(self, x):
        return self.net(x)

# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(title="Adversarial Phishing Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load everything at startup ─────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading models...")
model1 = Stage1Defender().to(device)
model1.load_state_dict(torch.load("models/stage1_defender_final.pt", map_location=device))
model1.eval()

model2 = Stage2Defender().to(device)
model2.load_state_dict(torch.load("models/stage2_defender_final.pt", map_location=device))
model2.eval()

print("Loading scalers...")
scaler1 = joblib.load("data/processed/scaler_stage1.pkl")
scaler2 = joblib.load("data/processed/scaler_stage2.pkl")

print("Loading Tranco domains...")
tranco_domains = load_tranco_domains()

print("Loading feature extractor...")
extractor = URLFeatureExtractor(
    tranco_domains=tranco_domains,
    use_whois=False   # enable at inference if WHOIS available
)

print("Loading training history...")
with open("data/processed/training_history.json") as f:
    training_history = json.load(f)

print(f"API ready on {device}")

# ── Inference logic ────────────────────────────────────────────────────────────
SUBCLASS_NAMES = {0: "phishing", 1: "defacement", 2: "malware"}

def score_single_url(url: str) -> dict:
    # extract features
    features = extractor.extract(url)  # shape (26,)

    # Stage 1 — binary
    features_s1 = np.delete(features, LEAKAGE_INDICES)
    features_s1_scaled = scaler1.transform(features_s1.reshape(1, -1))
    x1 = torch.FloatTensor(features_s1_scaled).to(device)

    with torch.no_grad():
        model1.eval()
        prob_malicious = torch.sigmoid(model1(x1)).item()

    if prob_malicious < config.STAGE1_THRESHOLD:
        return {
            "url": url,
            "verdict": "BENIGN",
            "malicious_probability": round(prob_malicious, 4),
            "subclass": None,
            "subclass_confidence": None,
        }

    # Stage 2 — subclass
    features_s2_scaled = scaler2.transform(features.reshape(1, -1))
    x2 = torch.FloatTensor(features_s2_scaled).to(device)

    with torch.no_grad():
        model2.eval()
        logits = model2(x2)
        probs2 = torch.softmax(logits, dim=1).cpu().numpy()[0]

    top_class = int(np.argmax(probs2))
    top_conf  = float(probs2[top_class])

    if top_conf >= config.STAGE2_THRESHOLD:
        subclass = SUBCLASS_NAMES[top_class]
    else:
        subclass = "unknown"

    return {
        "url": url,
        "verdict": "MALICIOUS",
        "malicious_probability": round(prob_malicious, 4),
        "subclass": subclass,
        "subclass_confidence": round(top_conf, 4),
    }

# ── Request/Response schemas ───────────────────────────────────────────────────
class URLRequest(BaseModel):
    url: str

class BatchRequest(BaseModel):
    urls: list[str]

# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.post("/score")
def score_url(request: URLRequest):
    return score_single_url(request.url)

@app.post("/score/batch")
def score_batch(request: BatchRequest):
    results = [score_single_url(url) for url in request.urls]
    return {"results": results}

@app.get("/model/status")
def model_status():
    rounds = training_history["round"]
    last_round = int(rounds[-1])
    return {
        "stage1_f1": training_history["defender1_f1"][-1],
        "stage2_f1": training_history["defender2_f1"][-1],
        "stage1_evasion_rate": training_history["evasion_stage1"][-1],
        "stage2_evasion_rate": training_history["evasion_stage2"][-1],
        "stage1_robustness": training_history["robustness_stage1"][-1],
        "stage2_robustness": training_history["robustness_stage2"][-1],
        "total_rounds": last_round,
        "device": str(device),
    }

@app.get("/model/history")
def model_history():
    return training_history