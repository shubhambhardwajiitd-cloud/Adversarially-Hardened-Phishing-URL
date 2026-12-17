"""
Confident-learning label cleaning (Northcutt et al., 2021).

The Kaggle "phishing" class contains many plainly legitimate pages
(``search.cpan.org/dist/PITA/``, ``cambridge.org/...isbn=...``), and some
benign rows look like phishing. A model trained on them learns the noise.

Method
------
1. Out-of-fold class probabilities from a character n-gram logistic
   regression, 5 folds grouped by registered domain (a URL is never scored by
   a model that saw its site).
2. Per-class threshold t_j = mean predicted probability of class j over rows
   labelled j (the model's average self-confidence on that class).
3. A row labelled i is flagged when another class j is the argmax AND
   p_j ≥ t_j, i.e. the model is as confident it's j as it typically is about
   real j rows.

Flagged rows are dropped from training. Results are cached by canonical URL.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import config

log = logging.getLogger("clean_labels")
NAMES = ["benign", "phishing", "defacement", "malware"]


def find_label_issues(canonical: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                      folds: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Return (issue mask, out-of-fold probabilities)."""
    t0 = time.time()
    P = np.zeros((len(labels), len(NAMES)))
    for k, (tr, te) in enumerate(GroupKFold(folds).split(canonical, labels, groups), 1):
        vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, max_features=300_000,
                              sublinear_tf=True, dtype=np.float32)
        A = vec.fit_transform(canonical[tr])
        clf = LogisticRegression(C=4, max_iter=300).fit(A, labels[tr])
        P[te] = clf.predict_proba(vec.transform(canonical[te]))
        log.info("label cleaning fold %d/%d (%.0fs)", k, folds, time.time() - t0)

    self_conf = P[np.arange(len(labels)), labels]
    thr = np.array([self_conf[labels == c].mean() for c in range(len(NAMES))])
    pred = P.argmax(1)
    issue = np.zeros(len(labels), dtype=bool)
    for j in range(len(NAMES)):
        issue |= (pred == j) & (labels != j) & (P[:, j] >= thr[j])
    for c in range(len(NAMES)):
        m = labels == c
        log.info("  %-10s flagged %6d / %6d (%.1f%%)", NAMES[c], (issue & m).sum(), m.sum(), 100 * (issue & m).mean() / max(m.mean(), 1e-9))
    return issue, P


def cached_label_issues(df: pd.DataFrame) -> set[str]:
    """Canonical URLs flagged as mislabelled (computed once, then cached)."""
    path = config.DATA_PROCESSED / "label_issues.csv"
    if path.exists():
        cached = pd.read_csv(path, keep_default_na=False)
        log.info("Using cached label issues (%d rows) from %s — delete it to recompute", len(cached), path.name)
        return set(cached["canonical"])
    labels = df["type"].map({n: i for i, n in enumerate(NAMES)}).to_numpy()
    issue, P = find_label_issues(df["canonical"].to_numpy(), labels, df["domain"].to_numpy())
    out = df.loc[issue, ["canonical", "type"]].copy()
    out["suggested"] = [NAMES[i] for i in P[issue].argmax(1)]
    out.to_csv(path, index=False)
    return set(out["canonical"])
