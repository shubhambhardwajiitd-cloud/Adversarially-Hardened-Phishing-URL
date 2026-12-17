"""
build_dataset.py — v2

Kaggle CSV → canonical, de-duplicated, balanced, domain-grouped dataset.

    py -3.14 src/data/build_dataset.py

Output (data/processed/):
    dataset_v2.npz   X (N, F) float32 · y_stage1 · y_stage2 (-1 = benign) · split (0/1/2)
    dataset_v2.csv   url, canonical url, registered domain, labels, split

Fixes over v1
-------------
* URLs are canonicalised (scheme and ``www.`` stripped) before de-duplication
  and feature extraction, so ``http://x.com/a`` and ``x.com/a`` are one URL
  and scheme presence can't leak the label.
* URLs that appear with conflicting labels are dropped.
* The split is grouped by registered domain: every URL of a site lands in the
  same split. v1 split row-wise, so a defaced site with 200 near-identical
  URLs ended up in train and test, which inflates test scores.
"""

from __future__ import annotations

import hashlib
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from src.data.feature_extractor import (  # noqa: E402
    FEATURE_NAMES, URLFeatureExtractor, canonicalize, registered_domain,
)
from src.data.clean_labels import cached_label_issues  # noqa: E402
from src.data.fetch_tranco import load_tranco_domains, load_tranco_ranked  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("build_dataset")

SPLIT_NAMES = {0: "train", 1: "val", 2: "test"}


def _domain_split(domain: str) -> int:
    """Deterministic train/val/test assignment from a hash of the domain."""
    h = int(hashlib.sha1(f"{config.RANDOM_SEED}:{domain}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < config.TRAIN_SPLIT:
        return 0
    if h < config.TRAIN_SPLIT + config.VAL_SPLIT:
        return 1
    return 2


def load_labelled_urls() -> pd.DataFrame:
    df = pd.read_csv(config.KAGGLE_CSV_PATH, usecols=["url", "type"], dtype=str)
    df["type"] = df["type"].str.strip().str.lower()
    df = df[df["type"].isin(config.KAGGLE_LABEL_MAP)].dropna()
    df["url"] = df["url"].str.strip()
    df = df[df["url"].str.len() > 0]
    log.info("Raw rows: %d", len(df))

    df["canonical"] = df["url"].map(canonicalize)
    n_labels = df.groupby("canonical")["type"].nunique()
    conflicting = n_labels[n_labels > 1].index
    df = df[~df["canonical"].isin(conflicting)]
    before = len(df)
    df = df.drop_duplicates(subset="canonical")
    log.info("Dropped %d URLs with conflicting labels, %d duplicates after canonicalisation",
             len(conflicting), before - len(df))

    df["label"] = df["type"].map(config.KAGGLE_LABEL_MAP).astype(np.int64)
    return df.reset_index(drop=True)


def balance(df: pd.DataFrame, extra_benign: int = 0) -> pd.DataFrame:
    """Keep every malicious URL and as many benign ones (Kaggle + ``extra_benign`` Tranco)."""
    if not config.BALANCE_BENIGN:
        return df
    mal = df[df["label"] > 0]
    ben = df[df["label"] == 0]
    ben = ben.sample(n=min(max(len(mal) - extra_benign, 0), len(ben)), random_state=config.RANDOM_SEED)
    return pd.concat([mal, ben]).sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)


def tranco_benign(tranco_ranked: list[str], malicious: set[str], seen: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Benign homepages from Tranco, plus a disjoint live-eval sample.

    The Kaggle benign class is almost all deep pages (11% bare domains vs 26%
    for phishing), so a bare popular domain like ``google.com`` looked
    malicious. Adding homepages of popular sites fixes that bias. Domains seen
    as malicious anywhere in Kaggle are excluded (compromised sites).
    """
    rng = np.random.default_rng(config.RANDOM_SEED)
    cand = [d for d in tranco_ranked if d not in malicious]
    # live eval: 300 of the most popular test-split domains that appear nowhere in training
    live = [d for d in cand[:20_000] if d not in seen and _domain_split(d) == 2][:config.LIVE_BENIGN_N]
    live_set = set(live)
    pool = np.array([d for d in cand if d not in live_set])
    # half from the top 100k (what users mostly visit), half from the long tail
    top = pool[:100_000]
    tail = pool[100_000:]
    n = config.TRANCO_BENIGN_N
    pick = np.concatenate([rng.choice(top, n // 2, replace=False), rng.choice(tail, n - n // 2, replace=False)])
    train = pd.DataFrame({"url": pick, "canonical": pick, "type": "benign", "label": 0, "source": "tranco"})
    live_df = pd.DataFrame({"url": live, "label": 0, "source": "tranco_top20k_unseen"})
    return train, live_df


def build_live_eval(benign: pd.DataFrame, exclude: set[str]) -> None:
    """Fresh out-of-distribution test: today's OpenPhish feed vs unseen popular sites."""
    feed = config.DATA_RAW / "live" / "openphish.txt"
    if not feed.exists():
        log.warning("No live feed at %s — skipping live eval set (run src/data/fetch_malicious.py)", feed)
        return
    urls = [u.strip() for u in feed.read_text(encoding="utf-8").splitlines() if u.strip()]
    mal = pd.DataFrame({"url": urls, "label": 1, "source": "openphish_live"})
    mal = mal[~mal["url"].map(canonicalize).isin(exclude)]
    out = pd.concat([mal, benign], ignore_index=True)
    out.to_csv(config.LIVE_EVAL_PATH, index=False)
    log.info("Live eval set: %d OpenPhish + %d unseen Tranco → %s", len(mal), len(benign), config.LIVE_EVAL_PATH.name)


def build() -> None:
    t0 = time.time()
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    df = load_labelled_urls()
    df["domain"] = df["url"].map(registered_domain)
    df["domain"] = df["domain"].where(df["domain"].astype(bool), df["canonical"])

    if config.CLEAN_LABELS:
        flagged = cached_label_issues(df)
        before = len(df)
        df = df[~df["canonical"].isin(flagged)].reset_index(drop=True)
        log.info("Confident learning removed %d likely-mislabelled URLs", before - len(df))

    tranco_ranked = load_tranco_ranked(config.TRANCO_PATH) if config.TRANCO_PATH.exists() else []
    extra = pd.DataFrame()
    if tranco_ranked and config.TRANCO_BENIGN_N:
        malicious_domains = set(df.loc[df["label"] > 0, "domain"])
        extra, live_benign = tranco_benign(tranco_ranked, malicious_domains, set(df["domain"]))
        build_live_eval(live_benign, set(df["canonical"]))
    df = balance(df, extra_benign=len(extra))
    if len(extra):
        extra["domain"] = extra["url"]
        df = pd.concat([df, extra], ignore_index=True).sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)
    df["split"] = df["domain"].map(_domain_split).astype(np.int8)
    df["y_stage1"] = (df["label"] > 0).astype(np.int64)
    df["y_stage2"] = np.where(df["label"] > 0, df["label"] - 1, -1).astype(np.int64)

    log.info("Balanced dataset: %d URLs, %d registered domains", len(df), df["domain"].nunique())
    log.info("Class counts:\n%s", df["type"].value_counts().to_string())
    log.info("Split × class:\n%s", pd.crosstab(df["split"].map(SPLIT_NAMES), df["type"]).to_string())

    tranco = load_tranco_domains(config.TRANCO_PATH) if config.TRANCO_PATH.exists() else set()
    if not tranco:
        log.warning("Tranco list missing — domain_in_tranco will be 0. Run src/data/fetch_tranco.py")
    extractor = URLFeatureExtractor(tranco_domains=tranco)

    log.info("Extracting %d features for %d URLs ...", len(FEATURE_NAMES), len(df))
    X = extractor.extract_batch(df["url"].tolist())
    assert np.isfinite(X).all(), "non-finite features"

    np.savez_compressed(
        config.DATASET_PATH,
        X=X,
        y_stage1=df["y_stage1"].to_numpy(),
        y_stage2=df["y_stage2"].to_numpy(),
        split=df["split"].to_numpy(),
        feature_names=np.array(FEATURE_NAMES),
    )
    df[["url", "canonical", "domain", "type", "y_stage1", "y_stage2", "split"]].to_csv(
        config.DATASET_PATH.with_suffix(".csv"), index=False
    )
    log.info("Saved %s  X=%s  in %.0fs", config.DATASET_PATH.name, X.shape, time.time() - t0)


if __name__ == "__main__":
    build()
