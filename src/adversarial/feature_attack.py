"""
White-box, constrained PGD on the lexical-feature branch.

The perturbation lives in standardised feature space (L∞ ball of radius ε),
touches only features an attacker can change (Tranco membership is
immutable), and is kept inside the physically possible range at every step.
``realise`` then rounds counts and flags and restores cross-feature
consistency (``url_length`` ≥ host + path + query, digits in URL ≥ digits in
host), so the reported robustness is on vectors a real URL could produce.

The URL-text branch is held fixed here; attacks on the text itself are in
``string_attack.py``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.data.feature_extractor import FEATURE_INDEX, FEATURE_SPECS


class FeatureConstraints:
    def __init__(self, device: torch.device | str = "cpu"):
        self.mutable = torch.tensor([s.mutable for s in FEATURE_SPECS], dtype=torch.float32, device=device)
        self.discrete = torch.tensor([s.kind in ("int", "bool") for s in FEATURE_SPECS], device=device)
        upper = [s.upper if s.upper is not None else float("inf") for s in FEATURE_SPECS]
        self.lo_raw = torch.zeros(len(FEATURE_SPECS), device=device)
        self.hi_raw = torch.tensor(upper, dtype=torch.float32, device=device)
        self._i = FEATURE_INDEX

    def bounds_scaled(self, scaler) -> tuple[torch.Tensor, torch.Tensor]:
        return scaler(self.lo_raw), scaler(torch.where(torch.isinf(self.hi_raw), torch.full_like(self.hi_raw, 1e6), self.hi_raw))

    def realise(self, raw: torch.Tensor) -> torch.Tensor:
        x = torch.maximum(torch.minimum(raw, self.hi_raw), self.lo_raw)
        x = torch.where(self.discrete, x.round(), x)
        i = self._i
        parts = x[:, i["host_length"]] + x[:, i["path_length"]] + x[:, i["query_length"]]
        x[:, i["url_length"]] = torch.maximum(x[:, i["url_length"]], parts)
        x[:, i["num_digits_url"]] = torch.maximum(x[:, i["num_digits_url"]], x[:, i["num_digits_host"]])
        return x


def _attack_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if logits.dim() == 1:
        return F.binary_cross_entropy_with_logits(logits, target.float())
    return F.cross_entropy(logits, target)


def pgd_features(
    model,
    char_repr: torch.Tensor,
    z: torch.Tensor,
    target: torch.Tensor,
    cons: FeatureConstraints,
    eps: float,
    steps: int,
    step_size: float | None = None,
    random_start: bool = True,
    kl_reference: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return adversarial *standardised* features.

    Maximises the loss on ``target``; with ``kl_reference`` (clean
    probabilities) it maximises the TRADES KL term instead.
    """
    step_size = step_size or 2.5 * eps / max(steps, 1)
    lo, hi = cons.bounds_scaled(model.scaler)
    mask = cons.mutable
    char_repr = char_repr.detach()
    z = z.detach()
    delta = (torch.empty_like(z).uniform_(-eps, eps) if random_start else torch.zeros_like(z)) * mask
    was_training = model.training
    model.eval()
    for _ in range(steps):
        delta.requires_grad_(True)
        logits = model.forward_from(char_repr, torch.clamp(z + delta, lo, hi))
        if kl_reference is None:
            loss = _attack_loss(logits, target)
        elif logits.dim() == 1:
            p = torch.sigmoid(logits)
            q = kl_reference
            loss = (q * torch.log((q + 1e-8) / (p + 1e-8)) + (1 - q) * torch.log((1 - q + 1e-8) / (1 - p + 1e-8))).mean()
        else:
            loss = F.kl_div(F.log_softmax(logits, dim=1), kl_reference, reduction="batchmean")
        (grad,) = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            delta = (delta + step_size * grad.sign() * mask).clamp(-eps, eps)
            delta = torch.clamp(z + delta, lo, hi) - z
    model.train(was_training)
    return torch.clamp(z + delta.detach(), lo, hi)


@torch.no_grad()
def robust_accuracy(model, ids, raw, target, eps, steps, restarts=1, batch=4096, threshold=0.5) -> float:
    """Share of samples still classified correctly after realised PGD."""
    dev = next(model.parameters()).device
    cons = FeatureConstraints(dev)
    model.eval()
    correct = []
    for i in range(0, len(ids), batch):
        b_ids, b_raw, b_t = ids[i:i + batch].to(dev), raw[i:i + batch].to(dev), target[i:i + batch].to(dev)
        hc = model.char(b_ids)
        z = model.scaler(b_raw)
        ok = torch.ones(len(b_ids), dtype=torch.bool, device=dev)
        for r in range(restarts):
            with torch.enable_grad():
                z_adv = pgd_features(model, hc, z, b_t, cons, eps, steps, random_start=r > 0 or restarts == 1)
            x_adv = cons.realise(model.scaler.inverse(z_adv))
            logits = model.forward_from(hc, model.scaler(x_adv))
            pred = (torch.sigmoid(logits) >= threshold).long() if logits.dim() == 1 else logits.argmax(1)
            ok &= pred == b_t
        correct.append(ok.cpu())
    return float(torch.cat(correct).float().mean()) if correct else float("nan")
