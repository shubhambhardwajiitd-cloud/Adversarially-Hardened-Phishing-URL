# Adversarially Hardened Phishing URL Detector

> A two-stage PyTorch classifier that flags malicious URLs and names their type (phishing, defacement or malware). It is hardened through 10 rounds of attacker-vs-defender training, and served through a FastAPI inference API.

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c?style=flat-square&logo=pytorch)
![FastAPI](https://img.shields.io/badge/FastAPI-inference-green?style=flat-square&logo=fastapi)
![scikit-learn](https://img.shields.io/badge/scikit--learn-preprocessing-f7931e?style=flat-square&logo=scikitlearn)

---

## What is this?

URL classifiers trained once on a static dataset are easy to evade: an attacker nudges a few lexical features (an extra subdomain, a shorter path, fewer digits) and the URL slips under the threshold. This project treats evasion as part of training:

- **Stage 1** decides *benign vs malicious*.
- **Stage 2** decides *which kind* of malicious: phishing, defacement or malware.
- **Three attacker networks**, one per malicious class, learn small bounded perturbations that push malicious URLs past the defenders.
- **10 adversarial rounds**: each round trains the attackers, generates adversarial examples, measures evasion, and retrains both defenders on a mix of clean and adversarial data.

**Headline result:** Stage 1 evasion rate dropped from **53.3% → 0.4%** (robustness 46.7% → 99.6%) over 10 rounds, while validation F1 stayed at **0.84–0.85**.

---

## Architecture

```
                  URL string
                      │
                      ▼
          URLFeatureExtractor (26 features)
   lengths · counts · entropy · booleans · ratios ·
     Tranco top-1M membership · structural features
                      │
                      ▼
  ┌──────────────────────────────────────────────┐
  │ Stage 1 Defender: binary                     │
  │ 24 features (2 leakage features dropped)     │
  │ MLP 24→128→64→32→1, BatchNorm, Dropout 0.3   │
  └──────────────────────────────────────────────┘
          │ benign                 │ malicious
          ▼                        ▼
     "BENIGN"     ┌──────────────────────────────────┐
                  │ Stage 2 Defender: 3-class        │
                  │ MLP 26→64→32→3, BatchNorm        │
                  │ softmax < 0.50 → "unknown"       │
                  └──────────────────────────────────┘
                                   │
                                   ▼
                 phishing / defacement / malware

        ▲ trained against ▲
  ┌──────────────────────────────────────────────┐
  │ Attackers (one per class), ε-bounded         │
  │ phishing ε=0.20 · defacement ε=0.15 ·        │
  │ malware ε=0.25                               │
  │ 6,000 adversarial examples per round,        │
  │ mixed in at 20%                              │
  └──────────────────────────────────────────────┘
```

---

## Dataset

| | Count |
|---|---|
| Total URLs | **425,390** |
| Benign | 212,695 |
| Malicious | 212,695 |
| ↳ Defacement | 95,308 |
| ↳ Phishing | 93,751 |
| ↳ Malware | 23,636 |
| Split | 70 / 15 / 15 (train / val / test), seed 42 |
| Stage 1 test set | 63,809 URLs |
| Stage 2 test set | 31,905 URLs |

Malicious and benign URLs come from the Kaggle malicious URL dataset. The [Tranco](https://tranco-list.eu/) top-1M list provides the `domain_in_tranco` reputation feature. `src/data/fetch_malicious.py` can also pull live feeds (OpenPhish, PhishStats, URLhaus) for fresh evaluation data.

### Data issues found and fixed

**Label leakage through the URL scheme.** An early version of the dataset used Tranco domains as the benign class. Only 253,787 of 324,239 URLs had a scheme (`http://` / `https://`), and whether a URL had one depended on which source it came from. So the model could learn the source instead of the threat. I switched to a balanced benign set from the same source as the malicious URLs, and dropped two features from Stage 1 that encode the source rather than the threat: `has_https` and `domain_in_tranco` (`LEAKAGE_FEATURE_INDICES = [12, 18]`).

**Duplicates.** I found 1,993 duplicate URLs.

**Class imbalance in Stage 2.** Malware has about 4× fewer samples than the other two classes, so it gets a smaller attacker budget (1,000 examples per round vs 2,000–3,000).

---

## Features (26)

| Group | Features |
|---|---|
| Length | `url_length`, `domain_length`, `path_length`, `query_length` |
| Counts | `num_dots`, `num_hyphens`, `num_slashes`, `num_at_symbols`, `num_special_chars`, `num_digits_in_domain`, `num_subdomains` |
| Entropy | `domain_entropy` (Shannon) |
| Boolean | `has_https`\*, `has_ip_address`, `has_port`, `has_double_slash`, `tld_is_suspicious` |
| Reputation | `domain_age_days` (WHOIS, optional), `domain_in_tranco`\* |
| Ratios | `digit_ratio`, `vowel_ratio`, `consonant_cluster_max` |
| Structure | `url_depth`, `has_redirect`, `tld_length`, `num_params` |

\* dropped from Stage 1 as leakage features.

---

## Results

### Baseline (before adversarial training), test set

| Model | Accuracy | Macro F1 |
|---|---|---|
| Stage 1 (benign vs malicious) | 0.85 | 0.85 |
| Stage 2 (phishing / defacement / malware) | 0.93 | 0.92 |

### Baseline attack success (attackers vs untrained defenders)

| Attacker | ε | Stage 1 evasion | Stage 2 evasion | Avg perturbation |
|---|---|---|---|---|
| Phishing | 0.20 | 39.0% | 13.5% | 0.017 |
| Defacement | 0.15 | 38.5% | 5.5% | 0.010 |
| Malware | 0.25 | 7.0% | 17.0% | 0.026 |

### Adversarial loop: 10 rounds

| Round | Stage 1 evasion | Stage 1 robustness | Stage 2 evasion | Stage 1 val F1 | Stage 2 val F1 |
|---|---|---|---|---|---|
| 1 | 53.3% | 46.7% | 55.6% | 0.839 | 0.914 |
| 2 | 46.5% | 53.5% | 69.5% | 0.845 | 0.911 |
| 3 | 42.7% | 57.3% | 45.7% | 0.842 | 0.913 |
| 4 | 1.4% | 98.6% | 82.9% | 0.844 | 0.908 |
| 5 | 0.8% | 99.2% | 81.0% | 0.843 | 0.913 |
| 6 | 0.3% | 99.7% | 79.1% | 0.845 | 0.912 |
| 7 | 1.6% | 98.4% | 81.4% | 0.844 | 0.910 |
| 8 | 0.8% | 99.2% | 78.3% | 0.841 | 0.909 |
| 9 | 0.0% | 100% | 87.8% | 0.842 | 0.912 |
| 10 | **0.4%** | **99.6%** | 88.1% | **0.847** | **0.914** |

![Adversarial loop history](data/processed/adversarial_loop_history.png)

### Final models, test set

| Model | Accuracy | Macro F1 | Notes |
|---|---|---|---|
| Stage 1 (threshold 0.78) | 0.78 | 0.78 | malicious recall 0.84 |
| Stage 1 (threshold 0.50) | 0.70 | 0.68 | malicious recall 0.97, benign recall 0.43 |
| Stage 2 | 0.89 | 0.89 | defacement recall 0.99, phishing precision 0.97 |

![Stage 1 final evaluation](data/processed/stage1_final_evaluation.png)
![Stage 2 final evaluation](data/processed/stage2_final_evaluation.png)

---

## Honest findings

1. **Stage 1 hardening worked.** Stage 1 evasion collapsed between rounds 3 and 4 and stayed under 2% for the remaining 7 rounds, with no loss in validation F1.

2. **Stage 2 was not hardened.** Its evasion rate *rose* from 55.6% to 88.1%. The attackers are optimised jointly against both stages, and once Stage 1 stopped being fooled, the attackers put their whole budget into confusing Stage 2's subclass decision. Mislabelling *which* kind of malicious a URL is matters less than missing it entirely, since Stage 1 still catches it, but this is the main open problem.

3. **Robustness cost clean accuracy.** Stage 1 test F1 fell from 0.85 to 0.78, and Stage 2 from 0.92 to 0.89. After adversarial training, Stage 1 skews towards "malicious", so the decision threshold has to be raised from 0.50 to 0.78 to recover a usable benign recall.

4. **Feature-space attacks are an approximation.** The attackers perturb scaled feature vectors, not real URL strings, so some perturbed vectors may not map back to a URL that could exist. The small average perturbation (0.010–0.026) keeps them close to real samples.

---

## WHOIS + DNS experiment

`models/With WHOIS and DNS/` holds an extended version with 30 features: it adds `dns_resolves`, `dns_ttl`, `has_mx_record`, `num_resolved_ips` and `num_digits_in_url`. Extracting features for all 425,390 URLs with 32 workers took **64.8 minutes**. On the full run, DNS resolution came back **0%**, even though a 50-URL sample resolved 35/50, so this branch is unfinished. Many of the malicious domains are also long dead (NXDOMAIN), which makes live-lookup features unreliable for historical datasets.

---

## API

`src/api/main.py` is a FastAPI server that loads the final models, the scalers and the Tranco list at startup.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/score` | Score a single URL |
| `POST` | `/score/batch` | Score a list of URLs |
| `GET` | `/model/status` | Final-round F1, evasion and robustness |
| `GET` | `/model/history` | Full 10-round training history |

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"url": "http://secure-paypal.com.login-verify.tk/account"}'
```

```json
{
  "url": "http://secure-paypal.com.login-verify.tk/account",
  "verdict": "MALICIOUS",
  "malicious_probability": 0.97,
  "subclass": "phishing",
  "subclass_confidence": 0.91
}
```

*(The values in this response are illustrative.)*

---

## How to run

```bash
# 1. Install dependencies
pip install torch numpy pandas scikit-learn joblib fastapi uvicorn pydantic requests tldextract

# 2. Download the Tranco top-1M list (the API needs it at startup)
python src/data/fetch_tranco.py

# 3. Start the API from the repo root (model paths are relative)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Docs are at `http://localhost:8000/docs`.

### Rebuilding the dataset

The raw and processed datasets (about 300 MB) are not in the repo because they exceed GitHub's file-size limits.

```bash
# Place the Kaggle CSV at data/raw/kaggle_malicious.csv, then:
python src/data/fetch_tranco.py
python src/data/build_dataset.py      # → data/processed/*.npy
```

Training, the attackers and the adversarial loop all live in `models/Adversarially hardened phishing url.ipynb`.

---

## Project structure

```
├── config.py                      ← all hyperparameters, paths, ε budgets
├── src/
│   ├── api/main.py                ← FastAPI inference server
│   └── data/
│       ├── feature_extractor.py   ← 26-feature URL extractor (+ optional WHOIS)
│       ├── build_dataset.py       ← merges sources, extracts features
│       ├── load_kaggle.py         ← loads and remaps Kaggle labels
│       ├── fetch_tranco.py        ← downloads the Tranco top-1M list
│       └── fetch_malicious.py     ← OpenPhish / PhishStats / URLhaus feeds
├── Notebooks/                     ← dataset building and EDA
├── models/
│   ├── Adversarially hardened phishing url.ipynb  ← training + adversarial loop
│   ├── With WHOIS and DNS/        ← 30-feature experiment
│   ├── stage1_defender_*.pt       ← per-round, best and final checkpoints
│   ├── stage2_defender_*.pt
│   └── attacker*_*.pt
└── data/processed/
    ├── scaler_stage1.pkl, scaler_stage2.pkl
    ├── training_history.json      ← per-round metrics
    └── *.png                      ← evaluation plots
```

---

## Known limitations

- **API threshold.** `config.STAGE1_THRESHOLD` is `0.50`, but the final Stage 1 model performs best at `0.78` (macro F1 0.78 vs 0.68). Raise it before relying on the API's verdicts.
- **Stage 2 is not adversarially robust.** See finding 2 above.
- **WHOIS is off at inference** (`use_whois=False`), so `domain_age_days` is always `-1`.
- **No persistence, auth or rate limiting** in the API, and CORS allows all origins.
- **Static dataset.** Phishing patterns drift. `config.py` reserves drift-detection settings (`DRIFT_CONFIDENCE_THRESHOLD = 0.65`), but drift detection is not implemented yet.

---

## Tech stack

| Component | Technology |
|---|---|
| Models | PyTorch (MLPs, BatchNorm, Dropout), CUDA |
| Preprocessing | scikit-learn `StandardScaler`, NumPy, pandas |
| Feature extraction | `urllib`, `tldextract`, optional `python-whois` / `dnspython` |
| API | FastAPI, Uvicorn, Pydantic |
| Data sources | Kaggle, Tranco, OpenPhish, PhishStats, URLhaus |
