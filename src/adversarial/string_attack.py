"""
Black-box, realisable attacker that edits URL strings.

``AdaptiveAttacker`` keeps one learned policy per malicious class: a
Thompson-sampling bandit over the mutation operators in ``mutations.py``. It
learns which edits currently lower the defender's score for that class, and
the policy carries across hardening rounds (with decay) so it keeps adapting
as the defender changes. This replaces v1's generator networks, which
produced feature vectors that no real URL could have.

The search itself is greedy: each step proposes ``n_candidates`` mutations
per URL, queries the defender once for all of them, and keeps the best one
if it lowers the score. It stops when the URL evades or the edit budget runs
out.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from src.adversarial.mutations import ALLOWED_OPS, OP_NAMES, apply_op

# score_fn(urls, stage2_classes) -> scores; lower is better for the attacker
ScoreFn = Callable[[list[str], np.ndarray], np.ndarray]


@dataclass
class AttackResult:
    urls: list[str]
    scores: np.ndarray
    success: np.ndarray
    edits: np.ndarray
    op_wins: dict[str, int] = field(default_factory=dict)

    @property
    def evasion_rate(self) -> float:
        return float(self.success.mean()) if len(self.success) else 0.0


class AdaptiveAttacker:
    def __init__(self, num_classes: int = 3, seed: int = 0):
        self.alpha = np.ones((num_classes, len(OP_NAMES)))
        self.beta = np.ones((num_classes, len(OP_NAMES)))
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    # policy ---------------------------------------------------------------
    def sample_op(self, cls: int) -> int:
        allowed = ALLOWED_OPS[int(cls)]
        draws = self.np_rng.beta(self.alpha[cls, list(allowed)], self.beta[cls, list(allowed)])
        return allowed[int(np.argmax(draws))]

    def decay(self, factor: float = 0.5) -> None:
        """Forget part of what worked: the defender has been retrained."""
        self.alpha = 1 + (self.alpha - 1) * factor
        self.beta = 1 + (self.beta - 1) * factor

    def policy(self) -> dict[str, dict[str, float]]:
        mean = self.alpha / (self.alpha + self.beta)
        return {str(c): {OP_NAMES[o]: round(float(mean[c, o]), 3) for o in ALLOWED_OPS[c]}
                for c in range(mean.shape[0])}

    # search ---------------------------------------------------------------
    def attack(
        self,
        urls: list[str],
        classes: np.ndarray,
        score_fn: ScoreFn,
        success_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        budget: int = 4,
        n_candidates: int = 12,
        learn: bool = True,
    ) -> AttackResult:
        classes = np.asarray(classes, dtype=np.int64)
        cur = list(urls)
        cur_score = score_fn(cur, classes)
        done = success_fn(cur_score, classes)
        edits = np.zeros(len(urls), dtype=np.int64)
        wins = {n: 0 for n in OP_NAMES}

        for _ in range(budget):
            active = np.flatnonzero(~done)
            if not len(active):
                break
            owner, ops, cands = [], [], []
            for i in active:
                seen = set()
                for _ in range(n_candidates):
                    op = self.sample_op(classes[i])
                    new = apply_op(cur[i], op, self.rng)
                    if new is None or new in seen:
                        if learn and new is None:
                            self.beta[classes[i], op] += 0.2   # inapplicable: mild penalty
                        continue
                    seen.add(new)
                    owner.append(i); ops.append(op); cands.append(new)
            if not cands:
                break
            owner_a = np.array(owner)
            s = score_fn(cands, classes[owner_a])

            # best candidate per URL
            order = np.lexsort((s, owner_a))
            first = np.ones(len(order), dtype=bool)
            first[1:] = owner_a[order][1:] != owner_a[order][:-1]
            best = order[first]
            best_set = set(best.tolist())
            for j in range(len(cands)):
                i, op = owner[j], ops[j]
                improved = s[j] < cur_score[i] - 1e-6
                if learn:
                    if j in best_set and improved:
                        self.alpha[classes[i], op] += 1
                    else:
                        self.beta[classes[i], op] += 0.25
            for j in best:
                i = owner[j]
                if s[j] < cur_score[i] - 1e-6:
                    cur[i], cur_score[i] = cands[j], s[j]
                    edits[i] += 1
                    wins[OP_NAMES[ops[j]]] += 1
            done = success_fn(cur_score, classes)

        return AttackResult(cur, cur_score, done, edits, wins)
