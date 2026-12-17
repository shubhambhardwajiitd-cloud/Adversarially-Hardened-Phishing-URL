"""
Training and evaluation primitives shared by the pipeline (``run.py``).

Stage 1: benign (0) vs malicious (1), sigmoid output, threshold calibrated on
validation. Stage 2: phishing / defacement / malware, softmax output,
malicious samples only.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

import config
from src.adversarial.feature_attack import FeatureConstraints, pgd_features, robust_accuracy
from src.adversarial.mutations import ALL_OPS, apply_op
from src.adversarial.string_attack import AdaptiveAttacker, AttackResult
from src.model.featurizer import Featurizer
from src.model.networks import HybridDefender

log = logging.getLogger("engine")


@dataclass
class Split:
    """Tensors for one split of one stage (kept on CPU, moved per batch)."""
    ids: torch.Tensor
    raw: torch.Tensor
    y: torch.Tensor
    urls: list[str]
    cls2: np.ndarray | None = None   # stage-2 class of each row (-1 benign)

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, idx: np.ndarray) -> "Split":
        idx_t = torch.as_tensor(idx)
        return Split(self.ids[idx_t], self.raw[idx_t], self.y[idx_t], [self.urls[i] for i in idx],
                     None if self.cls2 is None else self.cls2[idx])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(stage: int, train_raw: np.ndarray, device) -> HybridDefender:
    hidden = config.STAGE1_HIDDEN if stage == 1 else config.STAGE2_HIDDEN
    model = HybridDefender(train_raw.shape[1], 1 if stage == 1 else config.NUM_CLASSES_STAGE2,
                           hidden=hidden, dropout=config.DROPOUT)
    model.scaler.fit(train_raw)
    return model.to(device)


# ── losses ────────────────────────────────────────────────────────────────────

def _nat_loss(logits, y, class_weights=None):
    if logits.dim() == 1:
        return F.binary_cross_entropy_with_logits(logits, y.float())
    return F.cross_entropy(logits, y, weight=class_weights, label_smoothing=0.02)


def _kl(logits_adv, p_clean):
    if logits_adv.dim() == 1:
        p = torch.sigmoid(logits_adv).clamp(1e-6, 1 - 1e-6)
        q = p_clean.clamp(1e-6, 1 - 1e-6)
        return (q * torch.log(q / p) + (1 - q) * torch.log((1 - q) / (1 - p))).mean()
    return F.kl_div(F.log_softmax(logits_adv, dim=1), p_clean, reduction="batchmean")


# ── training ──────────────────────────────────────────────────────────────────

def train(model: HybridDefender, tr: Split, va: Split, *, epochs: int, lr: float,
          pool: Split | None = None, pool_frac: float = 0.3, trades_beta: float = 0.0,
          eps: float = config.ATTACK_EPSILON, patience: int | None = None,
          class_weights: torch.Tensor | None = None, tag: str = "") -> dict:
    """Train with optional adversarial pool and TRADES; keeps the best val epoch."""
    dev = next(model.parameters()).device
    cons = FeatureConstraints(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    bs = config.BATCH_SIZE
    n_clean = bs if pool is None or not len(pool) else int(bs * (1 - pool_frac))
    steps_per_epoch = max(1, len(tr) // n_clean)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch, pct_start=0.15)
    cw = class_weights.to(dev) if class_weights is not None else None

    best = {"score": -1.0, "epoch": 0, "state": None}
    bad = 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr))
        tot = 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * n_clean:(s + 1) * n_clean]
            ids, raw, y = tr.ids[idx], tr.raw[idx], tr.y[idx]
            if n_clean < bs:
                pidx = torch.randint(0, len(pool), (bs - n_clean,))
                ids = torch.cat([ids, pool.ids[pidx]]); raw = torch.cat([raw, pool.raw[pidx]]); y = torch.cat([y, pool.y[pidx]])
            ids, raw, y = ids.to(dev, non_blocking=True), raw.to(dev, non_blocking=True), y.to(dev, non_blocking=True)

            hc = model.char(ids)
            z = model.scaler(raw)
            logits = model.forward_from(hc, z)
            loss = _nat_loss(logits, y, cw)
            if trades_beta > 0:
                with torch.no_grad():
                    p_clean = torch.sigmoid(logits) if logits.dim() == 1 else torch.softmax(logits, 1)
                z_adv = pgd_features(model, hc, z, y, cons, eps, config.PGD_STEPS_TRAIN, kl_reference=p_clean)
                model.train()
                loss = loss + trades_beta * _kl(model.forward_from(hc, z_adv), p_clean)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item()

        m = evaluate_clean(model, va, stage=1 if model.num_outputs == 1 else 2)
        score = m["macro_f1"]
        log.info("%s epoch %2d | loss %.4f | val macro-F1 %.4f", tag, ep, tot / steps_per_epoch, score)
        if score > best["score"]:
            best = {"score": score, "epoch": ep, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if patience and bad >= patience:
                log.info("%s early stop at epoch %d (best %d)", tag, ep, best["epoch"])
                break
    model.load_state_dict(best["state"])
    return {"best_epoch": best["epoch"], "best_val_macro_f1": best["score"]}


# ── evaluation ────────────────────────────────────────────────────────────────

def predict(model: HybridDefender, sp: Split) -> np.ndarray:
    return model.predict_proba(sp.ids, sp.raw)


def calibrate_threshold(model: HybridDefender, va: Split) -> float:
    """Stage 1 threshold that maximises macro-F1 on validation."""
    p = predict(model, va)
    y = va.y.numpy()
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, (p >= t).astype(int), average="macro") for t in grid]
    return float(grid[int(np.argmax(scores))])


def evaluate_clean(model: HybridDefender, sp: Split, stage: int, threshold: float = 0.5) -> dict:
    p = predict(model, sp)
    y = sp.y.numpy()
    if stage == 1:
        pred = (p >= threshold).astype(int)
        return {
            "accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "precision_malicious": precision_score(y, pred, zero_division=0),
            "recall_malicious": recall_score(y, pred, zero_division=0),
            "false_positive_rate": float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)),
            "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
            "threshold": threshold,
            "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        }
    pred = p.argmax(1)
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "per_class_f1": f1_score(y, pred, average=None, labels=[0, 1, 2]).tolist(),
        "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    }


def make_scorer(model: HybridDefender, feat: Featurizer, stage: int):
    """score_fn / success_fn pair for the string attacker.

    Stage 1 score = P(malicious); success when it drops below the threshold.
    Stage 2 score = margin of the true class over the best other class;
    success when the margin is negative (subtype misclassified).
    """
    def score_fn(urls, classes):
        ids, raw = feat(urls)
        p = model.predict_proba(ids, raw)
        if stage == 1:
            return p.astype(np.float64)
        rows = np.arange(len(urls))
        true = p[rows, classes]
        other = p.copy(); other[rows, classes] = -1
        return (true - other.max(1)).astype(np.float64)
    return score_fn


def string_attack(model, feat, stage, urls, classes, *, threshold=0.5, budget=4, n_candidates=12,
                  attacker: AdaptiveAttacker | None = None, seed=0, learn=True) -> AttackResult:
    attacker = attacker or AdaptiveAttacker(seed=seed)
    if stage == 1:
        success = lambda s, c: s < threshold  # noqa: E731
    else:
        success = lambda s, c: s < 0  # noqa: E731
    return attacker.attack(list(urls), np.asarray(classes), make_scorer(model, feat, stage), success,
                           budget=budget, n_candidates=n_candidates, learn=learn)


def evasion_curve(res: AttackResult, budget: int) -> list[float]:
    """Evasion rate allowing at most k edits, for k = 0..budget."""
    return [float((res.success & (res.edits <= k)).mean()) for k in range(budget + 1)]


def random_mutations(urls: list[str], classes: np.ndarray | None, n_ops: tuple[int, int], seed: int) -> list[str]:
    """Apply 1..k random function-preserving edits (no defender in the loop)."""
    from src.adversarial.mutations import ALLOWED_OPS
    rng = random.Random(seed)
    out = []
    for i, u in enumerate(urls):
        allowed = ALLOWED_OPS[int(classes[i])] if classes is not None and classes[i] >= 0 else range(len(ALL_OPS))
        allowed = list(allowed)
        cur = u
        for _ in range(rng.randint(*n_ops)):
            new = apply_op(cur, rng.choice(allowed), rng)
            cur = new or cur
        out.append(cur)
    return out


def feature_robustness(model, sp: Split, stage: int, threshold: float, eps: float) -> float:
    return robust_accuracy(model, sp.ids, sp.raw, sp.y, eps, config.PGD_STEPS_EVAL,
                           restarts=config.PGD_RESTARTS_EVAL, threshold=threshold)
