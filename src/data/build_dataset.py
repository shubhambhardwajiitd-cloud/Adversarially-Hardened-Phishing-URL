"""
build_dataset.py
Merges Kaggle malicious URLs + Tranco benign URLs,
runs the 28-feature extractor over all of them,
splits into train/val/test, scales features, saves .npy files + scaler.pkl
"""

import sys
import logging
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config
from src.data.load_kaggle import load_kaggle_malicious
from src.data.fetch_tranco import load_tranco_urls, load_tranco_domains
from src.data.feature_extractor import URLFeatureExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def build_dataset():
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Load malicious URLs from Kaggle ───────────────────────────────
    log.info("Loading Kaggle malicious URLs...")
    kaggle_df = load_kaggle_malicious()  # returns DataFrame: ['url', 'label']

    # ── Step 2: Load benign URLs from Tranco ─────────────────────────────────
    log.info("Loading Tranco benign URLs...")
    tranco_urls = load_tranco_urls(sample=config.LEGIT_SAMPLE_SIZE)
    benign_df = pd.DataFrame({
        "url":   tranco_urls,
        "label": 0,
    })

    # ── Step 3: Combine ───────────────────────────────────────────────────────
    df = pd.concat([kaggle_df, benign_df], ignore_index=True)
    df = df.sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)

    log.info("Total dataset: %d URLs", len(df))
    log.info("Class distribution:\n%s", df["label"].value_counts().sort_index().rename(config.CLASS_NAMES))

    # ── Step 4: Build Tranco domain set for domain_in_tranco feature ─────────
    log.info("Loading Tranco domain set for feature extractor...")
    tranco_domain_set = load_tranco_domains()

    # ── Step 5: Extract features ──────────────────────────────────────────────
    log.info("Extracting features for %d URLs (no WHOIS)...", len(df))
    extractor = URLFeatureExtractor(
        tranco_domains=tranco_domain_set,
        use_whois=False,   # too slow for 446k URLs — domain_age_days will be -1
    )

    X = extractor.extract_batch(df["url"].tolist())
    y = df["label"].to_numpy(dtype=np.int64)

    log.info("Feature matrix shape: %s", X.shape)

    # ── Step 6: Train / Val / Test split ─────────────────────────────────────
    # First split off test set, then split remaining into train/val
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SPLIT,
        random_state=config.RANDOM_SEED,
        stratify=y,   # preserve class ratios in every split
    )

    val_ratio_adjusted = config.VAL_SPLIT / (config.TRAIN_SPLIT + config.VAL_SPLIT)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_ratio_adjusted,
        random_state=config.RANDOM_SEED,
        stratify=y_trainval,
    )

    log.info("Split sizes — train: %d | val: %d | test: %d", len(X_train), len(X_val), len(X_test))

    # ── Step 7: Scale features ────────────────────────────────────────────────
    # Fit on train only — transform val and test with same scaler
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # ── Step 8: Save everything ───────────────────────────────────────────────
    np.save(config.DATA_PROCESSED / "X_train.npy", X_train)
    np.save(config.DATA_PROCESSED / "X_val.npy",   X_val)
    np.save(config.DATA_PROCESSED / "X_test.npy",  X_test)
    np.save(config.DATA_PROCESSED / "y_train.npy", y_train)
    np.save(config.DATA_PROCESSED / "y_val.npy",   y_val)
    np.save(config.DATA_PROCESSED / "y_test.npy",  y_test)

    joblib.dump(scaler, config.DATA_PROCESSED / "scaler.pkl")

    log.info("Saved .npy files and scaler.pkl to %s", config.DATA_PROCESSED)

    # ── Step 9: Sanity check ──────────────────────────────────────────────────
    log.info("X_train stats — mean: %.4f | std: %.4f | min: %.4f | max: %.4f",
             X_train.mean(), X_train.std(), X_train.min(), X_train.max())

    for split_name, y_split in [("train", y_train), ("val", y_val), ("test", y_test)]:
        unique, counts = np.unique(y_split, return_counts=True)
        dist = {config.CLASS_NAMES[int(k)]: int(v) for k, v in zip(unique, counts)}
        log.info("%s label distribution: %s", split_name, dist)


if __name__ == "__main__":
    build_dataset()