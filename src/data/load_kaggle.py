# src/data/load_kaggle.py

import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))

from config import KAGGLE_CSV_PATH, KAGGLE_LABEL_MAP, SAMPLE_CAPS

def load_kaggle_malicious() -> pd.DataFrame:
    """
    Loads Kaggle CSV, extracts url + type columns only,
    filters out benign rows, maps labels to ints, applies sample caps.
    Returns DataFrame with columns: ['url', 'label']
    """
    if not KAGGLE_CSV_PATH.exists():
        raise FileNotFoundError(f"Kaggle CSV not found at: {KAGGLE_CSV_PATH}")

    df = pd.read_csv(KAGGLE_CSV_PATH, usecols=["url", "type"])

    # Normalize just in case
    df["type"] = df["type"].str.strip().str.lower()

    # Filter to malicious only
    df = df[df["type"].isin(KAGGLE_LABEL_MAP.keys())].copy()

    # Map string labels to ints
    df["label"] = df["type"].map(KAGGLE_LABEL_MAP)
    df = df[["url", "label"]].dropna()
    df["url"] = df["url"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["url"])

    # Apply per-class sample caps
    capped = []
    for class_int, cap in SAMPLE_CAPS.items():
        if class_int == 0:
            continue  # benign handled by fetch_tranco.py
        subset = df[df["label"] == class_int]
        if len(subset) > cap:
            subset = subset.sample(n=cap, random_state=42)
        capped.append(subset)

    df = pd.concat(capped).reset_index(drop=True)

    print(f"Loaded {len(df):,} malicious URLs from Kaggle")
    print(df["label"].value_counts().rename({1: "phishing", 2: "defacement", 3: "malware"}))

    return df



def load_kaggle_benign(n: int = 212_695) -> pd.DataFrame:
    df = pd.read_csv(KAGGLE_CSV_PATH, usecols=["url", "type"])
    df["type"] = df["type"].str.strip().str.lower()
    df = df[df["type"] == "benign"].copy()
    df = df.drop_duplicates(subset=["url"])
    df = df.sample(n=min(n, len(df)), random_state=42)
    df["label"] = 0
    df = df[["url", "label"]].reset_index(drop=True)
    print(f"Loaded {len(df):,} benign URLs from Kaggle")
    return df




if __name__ == "__main__":
    df = load_kaggle_malicious()
    print(df.head())