# Adversarially Robust Phishing URL Detection

A two-stage URL classifier (benign vs malicious → phishing / defacement / malware) that is
**hardened against an adaptive attacker who edits real URLs**, evaluated on a
domain-grouped test split and on live 2026 phishing feeds, and served through a FastAPI service
with drift monitoring.

| Test split (unseen domains) | Baseline | Hardened |
|---|---|---|
| Stage 1 macro-F1 (benign vs malicious) | 0.903 | 0.893 |
| Stage 1 ROC-AUC | 0.972 | 0.962 |
| Stage 2 macro-F1 (phishing / defacement / malware) | 0.926 | 0.916 |
| **String-space evasion, Stage 1 (≤6 URL edits)** | **80.3%** | **23.3%** |
| String-space evasion, Stage 2 (≤6 URL edits) | 85.5% | 44.8% |
| Feature-space PGD robust accuracy, Stage 1 (ε = 0.5) | 68.4% | 89.2% |
| Feature-space PGD robust accuracy, Stage 2 (ε = 0.5) | 56.1% | 91.9% |
| Live 2026 eval: false-positive rate on 300 unseen popular sites | 0.0% | 0.0% |
| Live 2026 eval: detection on 300 OpenPhish URLs | 62.7% | 61.3% |

Adversarial training cuts realistic attacker success by **3.4×** for about 1 point of clean F1.

---

## Why a v2

The first version reported high accuracy, but an audit found that the numbers did not hold up:

| Problem in v1 | Fix in v2 |
|---|---|
| Attacks were crafted in Stage 2's scaler space and fed to Stage 1 | One model bundle per stage with its scaler stored as model buffers |
| Scaler refit on all data (test included) after training | Scaler fitted on the training split only |
| Evasion measured on training data | Evasion measured on the held-out test split |
| Unconstrained feature perturbations (not real URLs) | A **string-space attacker** that edits actual URLs, plus constrained PGD |
| Row-level random split: same sites in train and test (~6 pt F1 inflation) | **Split grouped by registered domain** |
| Scheme leakage: 100% of defacement URLs have `http://`, 8% of benign | URLs **canonicalized** (scheme, `www.`, unreserved %-encoding stripped) |
| Label noise: `google.com`, `cambridge.org` etc. labelled phishing | **Confident learning** removed 29K likely mislabelled URLs |
| Benign set had few homepages, so popular homepages looked "phishy" | **30K Tranco homepages** added as benign; reputation feature |

## Data

- Kaggle *Malicious URLs* (651K URLs; benign, phishing, defacement, malware), canonicalized and deduplicated.
- Confident-learning cleaning (Northcutt et al.): out-of-fold char 3–5-gram TF-IDF + logistic
  regression, 5-fold `GroupKFold` by domain, per-class self-confidence thresholds.
- Tranco top-1M list: reputation feature (`domain_in_tranco`, immutable for the attacker) and 30K
  benign homepages (half from the top 100K, half from the tail).
- Final set: **385,922 URLs from 127,699 registered domains**, split 70 / 15 / 15 by a hash of the
  registered domain.
- **Live eval set** (never trained on): 300 OpenPhish URLs from December 2026 and 300 popular
  Tranco top-20K domains from the test split.

## Model

```
URL ──canonicalize──┬─ char ids (≤200) ─ Char-CNN (emb 48; 128 ch × kernels 3/5/7; masked max-pool) ─┐
                    └─ 30 lexical/host features ─ standardize ─ MLP ──────────────────────────────────┴─ fused head
```

- **Stage 1**: benign vs malicious, sigmoid output, threshold chosen on validation by macro-F1.
- **Stage 2**: phishing / defacement / malware, square-root class weights, label smoothing 0.02.

## Threat model and hardening

**String-space attacker (realistic).** 11 function-preserving URL edits:

- host: add / remove subdomain, swap TLD, clean the domain name
- path: append segment, add or drop query parameters, rename sensitive words, drop a directory,
  percent-encode a character, rename the payload file

Defacement URLs may only use path edits, since the attacker does not own the defaced site.
An **adaptive attacker** (Thompson-sampling bandit per class over edit types, greedy search, up to
6 edits, 16 candidates per step) learns which edits work against the current model.

**Feature-space attacker (worst case).** White-box L∞ PGD in standardized feature space with a
mutability mask, value bounds and rounding back to valid feature values.

**Hardening loop** (10 rounds):

1. The attacker attacks the current model on training URLs.
2. Successful adversarial URLs go into an accumulating pool (cap 120K), mixed at 30% per batch.
3. Training adds a TRADES-style KL term on feature PGD (β = 3) and random benign edits (so
   edited benign URLs are not flagged).
4. A round is rolled back if clean validation F1 drops by more than 1.5 points.
5. The round with the lowest validation evasion is kept.

Evasion against Stage 1 by attacker budget (test split):

| Edits | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Baseline | 23.6% | 40.4% | 55.6% | 66.4% | 75.4% | 80.3% |
| Hardened | 9.1% | 16.2% | 20.1% | 22.5% | 23.2% | 23.3% |

Plots: `reports/evasion_vs_budget.png`, `reports/hardening_rounds.png`, `reports/pipeline_confusion.png`.
All numbers: `reports/metrics.json`, `reports/history.json`.

## Limitations

- **Free-hosting phishing.** About 40% of live OpenPhish URLs are missed. Most of them sit on
  `pages.dev`, `gitbook.io`, `blogspot.com` and similar platforms, which the 2017-era training data
  barely covers. Adding recent phishing feeds and a shared-hosting feature is the next step.
- Live-set AUC is 0.999 for the baseline and 0.911 for the hardened model; hardening trades some
  ranking quality on clean live data for robustness.
- Edited benign URLs are flagged at 18%, against 11% for unedited benign URLs.
- URL-only: no page content, WHOIS or DNS signals.

## Run it

```bash
pip install -r requirements-dev.txt          # torch, pandas, scikit-learn, tldextract, fastapi …

python src/data/fetch_tranco.py              # Tranco top-1M
python src/data/fetch_malicious.py           # OpenPhish snapshot (URLhaus needs URLHAUS_AUTH_KEY)
python src/data/build_dataset.py             # clean, split, build dataset_v2.npz + live_eval.csv
python -m src.training.run                   # baseline + 10 hardening rounds (~72 min on an RTX 2050)
python -m src.training.run --quick           # 2-3 minute smoke run

python -m src.inference.cli google.com "http://secure-login.paypal-verify.tk/account/update.php"
pytest -q                                    # 35 tests
```

## API

```bash
uvicorn src.api.main:app --port 8000
# or
docker build -t phish-url . && docker run -p 8000:8000 -e PHISH_API_KEY=change-me phish-url
```

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /ready` | Liveness / model loaded |
| `POST /v1/score` | One URL → verdict, probability, risk level, class, top-3 signals |
| `POST /v1/score/batch` | Up to 1,000 URLs |
| `GET /v1/model` | Model version, threshold, schema hash, test metrics |
| `GET /v1/monitor/drift` | PSI drift of inputs and scores vs the training reference |

Hardening for production: API key (`PHISH_API_KEY`, constant-time compare), rate limit
(`PHISH_RATE_LIMIT`), input validation (length, control characters, batch size), request IDs and
timing headers, `torch.load(weights_only=True)`, feature-schema hash check on load, and
gradient × input explanations.

## Project structure

```
config.py                  all settings
src/data/                  fetching, canonicalization + features, label cleaning, dataset build
src/model/                 char encoding, networks, featurizer, model bundle (save/load)
src/adversarial/           URL mutations, adaptive string attacker, constrained feature PGD
src/training/              training engine, full pipeline (run.py), plots
src/inference/             predictor + CLI
src/monitoring/            PSI drift monitor
src/api/                   FastAPI service
tests/                     35 pytest tests
legacy/v1/                 original notebooks, checkpoints and results
```
