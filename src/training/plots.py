"""Report figures written next to metrics.json."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BASE, HARD = "#8a8f98", "#2563eb"


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_plots(metrics: dict, history: dict, out: Path) -> None:
    b, h = metrics["baseline"], metrics["hardened"]

    # 1. evasion vs edit budget
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in [(axes[0], "stage1_string_attack", "Stage 1: malicious URL passes as benign"),
                           (axes[1], "stage2_string_attack", "Stage 2: subtype misclassified")]:
        k = np.arange(len(b[key]["evasion_by_budget"]))
        ax.plot(k, np.array(b[key]["evasion_by_budget"]) * 100, "o-", color=BASE, label="baseline")
        ax.plot(k, np.array(h[key]["evasion_by_budget"]) * 100, "o-", color=HARD, label="hardened")
        ax.set_xlabel("max URL edits allowed"); ax.set_ylabel("evasion rate (%)")
        ax.set_title(title, fontsize=11); ax.grid(alpha=0.3); ax.legend(); ax.set_ylim(bottom=0)
    _save(fig, out / "evasion_vs_budget.png")

    # 2. hardening rounds
    r = history["round"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, s in [(axes[0], "s1"), (axes[1], "s2")]:
        ax.plot(r, np.array(history[f"{s}_val_evasion"]) * 100, "o-", color="#dc2626", label="val evasion (%)")
        ax2 = ax.twinx()
        ax2.plot(r, history[f"{s}_val_f1"], "s--", color=HARD, label="val macro-F1")
        ax.set_xlabel("round"); ax.set_ylabel("evasion (%)"); ax2.set_ylabel("macro-F1")
        ax.set_title(f"Stage {s[1]} hardening", fontsize=11); ax.grid(alpha=0.3)
        ax.legend(loc="upper left"); ax2.legend(loc="upper right")
    _save(fig, out / "hardening_rounds.png")

    # 3. pipeline confusion matrix (hardened)
    cm = np.array(h["pipeline"]["confusion_4class"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True)
    labels = ["benign", "phishing", "defacement", "malware"]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xticks(range(4), labels, rotation=20); ax.set_yticks(range(4), labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("End-to-end pipeline (test)", fontsize=11)
    _save(fig, out / "pipeline_confusion.png")
