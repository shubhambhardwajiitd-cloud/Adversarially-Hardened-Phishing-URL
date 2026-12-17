"""
End-to-end training pipeline.

    py -3.14 -m src.training.run                # full run
    py -3.14 -m src.training.run --quick        # smoke run on a small subset

1. Load dataset_v2 (domain-grouped split) and encode URLs.
2. Train baseline Stage 1 and Stage 2 defenders on clean data.
3. Hardening rounds: the adaptive attacker edits real URLs to evade the
   current defenders; the defenders are fine-tuned on clean data + an
   accumulating pool of those adversarial URLs + randomly edited benign URLs
   (so an edit by itself never becomes a "malicious" signal), with a TRADES
   penalty on the feature branch. A round is kept only if clean val macro-F1
   stays within MAX_CLEAN_F1_DROP of the baseline.
4. Calibrate the Stage 1 threshold on validation.
5. Evaluate baseline vs hardened on the untouched test split and write
   artifacts/ (model bundles) and reports/ (metrics.json, history.json, plots).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config
from src.adversarial.string_attack import AdaptiveAttacker
from src.model.bundle import reference_stats, save_bundle
from src.model.encoding import encode_batch
from src.model.featurizer import Featurizer
from src.training import engine as E

log = logging.getLogger("run")
S2_NAMES = [config.STAGE2_CLASS_NAMES[i] for i in range(3)]


# ── data ──────────────────────────────────────────────────────────────────────

def load_data(quick: bool) -> dict:
    d = np.load(config.DATASET_PATH)
    urls = pd.read_csv(config.DATASET_PATH.with_suffix(".csv"), usecols=["url"])["url"].astype(str).tolist()
    ids_path = config.DATA_PROCESSED / "ids_v2.npy"
    fresh = ids_path.exists() and ids_path.stat().st_mtime > config.DATASET_PATH.stat().st_mtime
    if fresh and np.load(ids_path, mmap_mode="r").shape[0] == len(urls):
        ids = np.load(ids_path)
    else:
        log.info("Encoding %d URLs ...", len(urls))
        ids = encode_batch(urls)
        np.save(ids_path, ids)
    X, y1, y2, split = d["X"], d["y_stage1"], d["y_stage2"], d["split"]

    if quick:
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(len(urls), size=40_000, replace=False))
        X, y1, y2, split, ids = X[keep], y1[keep], y2[keep], split[keep], ids[keep]
        urls = [urls[i] for i in keep]

    out = {}
    for s, name in enumerate(["train", "val", "test"]):
        m = np.flatnonzero(split == s)
        out[f"s1_{name}"] = E.Split(torch.from_numpy(ids[m]), torch.from_numpy(X[m]), torch.from_numpy(y1[m]),
                                    [urls[i] for i in m], y2[m])
        mm = m[y2[m] >= 0]
        out[f"s2_{name}"] = E.Split(torch.from_numpy(ids[mm]), torch.from_numpy(X[mm]), torch.from_numpy(y2[mm]),
                                    [urls[i] for i in mm], y2[mm])
    for k, v in out.items():
        log.info("%-9s %7d rows", k, len(v))
    return out


def stage2_class_weights(tr: E.Split) -> torch.Tensor:
    counts = np.bincount(tr.y.numpy(), minlength=3).astype(np.float64)
    w = counts.sum() / (3 * np.maximum(counts, 1))
    return torch.tensor(np.sqrt(w), dtype=torch.float32)   # sqrt: soften, malware is ~5x rarer


def sample_malicious(sp: E.Split, per_class: dict[int, int], rng) -> np.ndarray:
    idx = []
    for c, n in per_class.items():
        pool = np.flatnonzero(sp.cls2 == c)
        idx.append(rng.choice(pool, size=min(n, len(pool)), replace=False))
    return np.concatenate(idx)


def to_split(feat: Featurizer, urls: list[str], y: np.ndarray, cls2: np.ndarray) -> E.Split:
    ids, raw = feat(urls)
    return E.Split(ids, raw, torch.as_tensor(y, dtype=torch.long), urls, cls2)


def cat_splits(a: E.Split | None, b: E.Split, cap: int) -> E.Split:
    if a is None:
        out = b
    else:
        out = E.Split(torch.cat([a.ids, b.ids]), torch.cat([a.raw, b.raw]), torch.cat([a.y, b.y]),
                      a.urls + b.urls, np.concatenate([a.cls2, b.cls2]))
    if len(out) > cap:   # keep the most recent examples
        out = out.subset(np.arange(len(out) - cap, len(out)))
    return out


# ── evaluation helpers ────────────────────────────────────────────────────────

def val_attack(model, feat, stage, sp: E.Split, threshold, n_per_class, seed) -> float:
    """Evasion rate of a fresh adaptive attacker on validation malicious URLs."""
    rng = np.random.default_rng(seed)
    if stage == 1:
        idx = sample_malicious(sp, {0: n_per_class, 1: n_per_class, 2: n_per_class}, rng)
        # only attack URLs the model currently catches
        p = model.predict_proba(sp.ids[idx], sp.raw[idx])
        idx = idx[p >= threshold]
    else:
        idx = sample_malicious(sp, {0: n_per_class, 1: n_per_class, 2: n_per_class}, rng)
        p = model.predict_proba(sp.ids[idx], sp.raw[idx])
        idx = idx[p.argmax(1) == sp.y.numpy()[idx]]
    res = E.string_attack(model, feat, stage, [sp.urls[i] for i in idx], sp.cls2[idx],
                          threshold=threshold, budget=4, n_candidates=12, seed=seed)
    return res.evasion_rate


def full_test_eval(name, m1, thr, m2, feat, data, budget, n_attack, seed=123) -> dict:
    t1, t2 = data["s1_test"], data["s2_test"]
    out = {"stage1": E.evaluate_clean(m1, t1, 1, thr), "stage2": E.evaluate_clean(m2, t2, 2)}

    # end-to-end pipeline: benign / phishing / defacement / malware
    p1 = E.predict(m1, t1)
    p2 = m2.predict_proba(t1.ids, t1.raw).argmax(1)
    pred4 = np.where(p1 >= thr, p2 + 1, 0)
    true4 = t1.cls2 + 1
    from sklearn.metrics import confusion_matrix, f1_score
    out["pipeline"] = {"macro_f1_4class": f1_score(true4, pred4, average="macro"),
                       "accuracy_4class": float((true4 == pred4).mean()),
                       "confusion_4class": confusion_matrix(true4, pred4, labels=[0, 1, 2, 3]).tolist()}

    rng = np.random.default_rng(seed)
    # string attack — stage 1 (evade detection), on malicious test URLs currently caught
    idx = sample_malicious(t1, {0: n_attack, 1: n_attack, 2: n_attack}, rng)
    idx = idx[p1[idx] >= thr]
    res = E.string_attack(m1, feat, 1, [t1.urls[i] for i in idx], t1.cls2[idx], threshold=thr,
                          budget=budget, n_candidates=16, seed=seed)
    per_class = {S2_NAMES[c]: float(res.success[t1.cls2[idx] == c].mean()) for c in range(3)}
    out["stage1_string_attack"] = {"n": int(len(idx)), "evasion": res.evasion_rate,
                                   "evasion_by_budget": E.evasion_curve(res, budget),
                                   "evasion_by_class": per_class, "winning_edits": res.op_wins}
    # string attack — stage 2 (change the predicted subtype)
    p2t = E.predict(m2, t2)
    idx2 = sample_malicious(t2, {0: n_attack, 1: n_attack, 2: n_attack}, rng)
    idx2 = idx2[p2t[idx2].argmax(1) == t2.y.numpy()[idx2]]
    res2 = E.string_attack(m2, feat, 2, [t2.urls[i] for i in idx2], t2.cls2[idx2],
                           budget=budget, n_candidates=16, seed=seed)
    out["stage2_string_attack"] = {"n": int(len(idx2)), "evasion": res2.evasion_rate,
                                   "evasion_by_budget": E.evasion_curve(res2, budget),
                                   "evasion_by_class": {S2_NAMES[c]: float(res2.success[t2.cls2[idx2] == c].mean()) for c in range(3)},
                                   "winning_edits": res2.op_wins}

    # benign URLs with random harmless edits must not start getting flagged
    ben = np.flatnonzero(t1.y.numpy() == 0)
    ben = rng.choice(ben, size=min(5000, len(ben)), replace=False)
    mutated = E.random_mutations([t1.urls[i] for i in ben], None, (1, 3), seed)
    ids_b, raw_b = feat(mutated)
    pb = m1.predict_proba(ids_b, raw_b)
    out["benign_edited_fpr"] = float((pb >= thr).mean())
    out["benign_clean_fpr_same_sample"] = float((p1[ben] >= thr).mean())

    # live, out-of-distribution: today's OpenPhish feed vs popular sites never seen in training
    if config.LIVE_EVAL_PATH.exists():
        live = pd.read_csv(config.LIVE_EVAL_PATH, keep_default_na=False)
        ids_l, raw_l = feat(live["url"].astype(str).tolist())
        pl = m1.predict_proba(ids_l, raw_l)
        yl = live["label"].to_numpy()
        pred_l = (pl >= thr).astype(int)
        from sklearn.metrics import roc_auc_score
        out["live"] = {"n_malicious": int(yl.sum()), "n_benign": int((yl == 0).sum()),
                       "detection_rate": float(pred_l[yl == 1].mean()),
                       "false_positive_rate": float(pred_l[yl == 0].mean()),
                       "macro_f1": f1_score(yl, pred_l, average="macro"),
                       "roc_auc": float(roc_auc_score(yl, pl))}
        log.info("[%s] live: detection %.3f | FPR %.3f | AUC %.3f", name, out["live"]["detection_rate"],
                 out["live"]["false_positive_rate"], out["live"]["roc_auc"])

    # white-box feature-space PGD (realised), malicious only
    mal = t1.subset(np.flatnonzero(t1.y.numpy() == 1))
    out["stage1_feature_pgd_robust_acc"] = {str(e): E.feature_robustness(m1, mal, 1, thr, e) for e in config.EVAL_EPSILONS}
    out["stage2_feature_pgd_robust_acc"] = {str(e): E.feature_robustness(m2, t2, 2, 0.5, e) for e in config.EVAL_EPSILONS}
    log.info("[%s] S1 F1 %.4f | S2 F1 %.4f | S1 string evasion %.3f | S2 string evasion %.3f",
             name, out["stage1"]["macro_f1"], out["stage2"]["macro_f1"],
             out["stage1_string_attack"]["evasion"], out["stage2_string_attack"]["evasion"])
    return out


# ── pipeline ──────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small smoke run")
    ap.add_argument("--rounds", type=int, default=config.NUM_ROUNDS)
    args = ap.parse_args()

    run_dir = config.REPORTS_DIR
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "train.log", mode="w", encoding="utf-8")])
    E.set_seed(config.RANDOM_SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()
    log.info("device=%s quick=%s", dev, args.quick)

    feat = Featurizer.from_config()
    if not feat.has_reputation:
        log.warning("Tranco list not found — domain_in_tranco will be 0 everywhere")
    data = load_data(args.quick)
    scale = 0.1 if args.quick else 1.0
    epochs = 3 if args.quick else config.BASELINE_EPOCHS
    n_val_attack = 60 if args.quick else 500
    n_test_attack = 80 if args.quick else 1000
    rounds = 2 if args.quick else args.rounds
    cw2 = stage2_class_weights(data["s2_train"])

    # ── 1. baseline ──────────────────────────────────────────────────────────
    m1 = E.build_model(1, data["s1_train"].raw.numpy(), dev)
    info1 = E.train(m1, data["s1_train"], data["s1_val"], epochs=epochs, lr=config.LR,
                    patience=config.EARLY_STOP_PATIENCE, tag="[S1 base]")
    m2 = E.build_model(2, data["s2_train"].raw.numpy(), dev)
    info2 = E.train(m2, data["s2_train"], data["s2_val"], epochs=epochs, lr=config.LR,
                    patience=config.EARLY_STOP_PATIENCE, class_weights=cw2, tag="[S2 base]")
    thr_base = E.calibrate_threshold(m1, data["s1_val"])
    base1, base2 = copy.deepcopy(m1), copy.deepcopy(m2)
    base_f1_1 = E.evaluate_clean(m1, data["s1_val"], 1, thr_base)["macro_f1"]
    base_f1_2 = E.evaluate_clean(m2, data["s2_val"], 2)["macro_f1"]
    log.info("Baseline val: S1 macro-F1 %.4f (thr %.2f) | S2 macro-F1 %.4f", base_f1_1, thr_base, base_f1_2)

    # ── 2. hardening rounds ──────────────────────────────────────────────────
    rng = np.random.default_rng(config.RANDOM_SEED)
    atk1, atk2 = AdaptiveAttacker(seed=1), AdaptiveAttacker(seed=2)
    pool1 = pool2 = None
    thr = thr_base
    per_class = {c: max(50, int(n * scale)) for c, n in config.ATTACKER_EXAMPLES_PER_ROUND.items()}
    history = {k: [] for k in ["round", "s1_attack_evasion_train", "s2_attack_evasion_train",
                               "s1_val_f1", "s2_val_f1", "s1_val_evasion", "s2_val_evasion",
                               "s1_kept", "s2_kept", "threshold"]}
    r0_ev1 = val_attack(m1, feat, 1, data["s1_val"], thr, n_val_attack, seed=999)
    r0_ev2 = val_attack(m2, feat, 2, data["s2_val"], 0.5, n_val_attack, seed=999)
    history["round"].append(0); history["s1_attack_evasion_train"].append(None); history["s2_attack_evasion_train"].append(None)
    history["s1_val_f1"].append(base_f1_1); history["s2_val_f1"].append(base_f1_2)
    history["s1_val_evasion"].append(r0_ev1); history["s2_val_evasion"].append(r0_ev2)
    history["s1_kept"].append(True); history["s2_kept"].append(True); history["threshold"].append(thr)
    log.info("Round 0 (baseline) val evasion: S1 %.3f | S2 %.3f", r0_ev1, r0_ev2)

    best1 = {"ev": r0_ev1, "state": copy.deepcopy(m1.state_dict()), "thr": thr, "round": 0}
    best2 = {"ev": r0_ev2, "state": copy.deepcopy(m2.state_dict()), "round": 0}

    for r in range(1, rounds + 1):
        t_r = time.time()
        log.info("=" * 60 + f"\nROUND {r}/{rounds}")
        tr1, tr2 = data["s1_train"], data["s2_train"]

        # Stage 1: attacker tries to make malicious URLs look benign
        idx = sample_malicious(tr1, per_class, rng)
        res1 = E.string_attack(m1, feat, 1, [tr1.urls[i] for i in idx], tr1.cls2[idx], threshold=thr,
                               budget=4, n_candidates=12, attacker=atk1)
        ben = rng.choice(np.flatnonzero(tr1.y.numpy() == 0), size=len(idx), replace=False)
        ben_urls = E.random_mutations([tr1.urls[i] for i in ben], None, (1, 3), seed=r)
        new1 = to_split(feat, res1.urls + ben_urls,
                        np.r_[np.ones(len(idx)), np.zeros(len(ben))].astype(np.int64),
                        np.r_[tr1.cls2[idx], np.full(len(ben), -1)])
        pool1 = cat_splits(pool1, new1, cap=int(120_000 * scale) or 1)

        # Stage 2: attacker tries to change the predicted subtype
        idx2 = sample_malicious(tr2, per_class, rng)
        res2 = E.string_attack(m2, feat, 2, [tr2.urls[i] for i in idx2], tr2.cls2[idx2],
                               budget=4, n_candidates=12, attacker=atk2)
        rnd2 = sample_malicious(tr2, per_class, rng)
        rnd2_urls = E.random_mutations([tr2.urls[i] for i in rnd2], tr2.cls2[rnd2], (1, 3), seed=100 + r)
        new2 = to_split(feat, res2.urls + rnd2_urls, np.r_[tr2.cls2[idx2], tr2.cls2[rnd2]],
                        np.r_[tr2.cls2[idx2], tr2.cls2[rnd2]])
        pool2 = cat_splits(pool2, new2, cap=int(120_000 * scale) or 1)
        log.info("attack on train: S1 evasion %.3f | S2 evasion %.3f | pools %d / %d",
                 res1.evasion_rate, res2.evasion_rate, len(pool1), len(pool2))
        atk1.decay(); atk2.decay()

        # fine-tune
        prev1, prev2 = copy.deepcopy(m1.state_dict()), copy.deepcopy(m2.state_dict())
        E.train(m1, tr1, data["s1_val"], epochs=config.EPOCHS_PER_ROUND if not args.quick else 1,
                lr=config.LR / 4, pool=pool1, pool_frac=0.3, trades_beta=config.TRADES_BETA, tag=f"[S1 r{r}]")
        E.train(m2, tr2, data["s2_val"], epochs=config.EPOCHS_PER_ROUND if not args.quick else 1,
                lr=config.LR / 4, pool=pool2, pool_frac=0.3, trades_beta=config.TRADES_BETA,
                class_weights=cw2, tag=f"[S2 r{r}]")
        thr_r = E.calibrate_threshold(m1, data["s1_val"])
        f1_1 = E.evaluate_clean(m1, data["s1_val"], 1, thr_r)["macro_f1"]
        f1_2 = E.evaluate_clean(m2, data["s2_val"], 2)["macro_f1"]
        ev1 = val_attack(m1, feat, 1, data["s1_val"], thr_r, n_val_attack, seed=999)
        ev2 = val_attack(m2, feat, 2, data["s2_val"], 0.5, n_val_attack, seed=999)

        kept1 = f1_1 >= base_f1_1 - config.MAX_CLEAN_F1_DROP
        kept2 = f1_2 >= base_f1_2 - config.MAX_CLEAN_F1_DROP
        if kept1:
            thr = thr_r
            if ev1 < best1["ev"]:
                best1 = {"ev": ev1, "state": copy.deepcopy(m1.state_dict()), "thr": thr_r, "round": r}
        else:
            m1.load_state_dict(prev1)   # roll back: too much clean accuracy lost
        if kept2:
            if ev2 < best2["ev"]:
                best2 = {"ev": ev2, "state": copy.deepcopy(m2.state_dict()), "round": r}
        else:
            m2.load_state_dict(prev2)

        for k, v in [("round", r), ("s1_attack_evasion_train", res1.evasion_rate),
                     ("s2_attack_evasion_train", res2.evasion_rate), ("s1_val_f1", f1_1), ("s2_val_f1", f1_2),
                     ("s1_val_evasion", ev1), ("s2_val_evasion", ev2), ("s1_kept", kept1), ("s2_kept", kept2),
                     ("threshold", thr_r)]:
            history[k].append(v)
        log.info("Round %d: val S1 F1 %.4f evasion %.3f %s | val S2 F1 %.4f evasion %.3f %s | %.0fs",
                 r, f1_1, ev1, "kept" if kept1 else "ROLLED BACK", f1_2, ev2, "kept" if kept2 else "ROLLED BACK",
                 time.time() - t_r)

    m1.load_state_dict(best1["state"]); thr = best1["thr"]
    m2.load_state_dict(best2["state"])
    log.info("Selected S1 round %d (val evasion %.3f), S2 round %d (val evasion %.3f)",
             best1["round"], best1["ev"], best2["round"], best2["ev"])

    # ── 3. test evaluation ───────────────────────────────────────────────────
    budget = 6
    metrics = {
        "dataset": {k: len(v) for k, v in data.items()},
        "baseline": full_test_eval("baseline", base1, thr_base, base2, feat, data, budget, n_test_attack),
        "hardened": full_test_eval("hardened", m1, thr, m2, feat, data, budget, n_test_attack),
        "selected_rounds": {"stage1": best1["round"], "stage2": best2["round"]},
        "thresholds": {"baseline": thr_base, "hardened": thr},
        "attacker_policy_learned": {"stage1": atk1.policy(), "stage2": atk2.policy()},
        "baseline_training": {"stage1": info1, "stage2": info2},
        "runtime_minutes": round((time.time() - t_start) / 60, 1),
        "quick": args.quick,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    (run_dir / "history.json").write_text(json.dumps(history, indent=2, default=float))

    # ── 4. bundles ───────────────────────────────────────────────────────────
    out_dir = config.ARTIFACTS_DIR if not args.quick else config.ARTIFACTS_DIR / "quick"
    p_val = E.predict(m1, data["s1_val"])
    ref = reference_stats(data["s1_val"].raw.numpy(), p_val)
    save_bundle(out_dir / "stage1.pt", m1, stage=1, hidden=config.STAGE1_HIDDEN, threshold=thr,
                class_names=["benign", "malicious"], metrics=metrics["hardened"]["stage1"], reference=ref)
    save_bundle(out_dir / "stage2.pt", m2, stage=2, hidden=config.STAGE2_HIDDEN, threshold=None,
                class_names=S2_NAMES, metrics=metrics["hardened"]["stage2"])
    save_bundle(out_dir / "baseline_stage1.pt", base1, stage=1, hidden=config.STAGE1_HIDDEN, threshold=thr_base,
                class_names=["benign", "malicious"], metrics=metrics["baseline"]["stage1"])
    save_bundle(out_dir / "baseline_stage2.pt", base2, stage=2, hidden=config.STAGE2_HIDDEN, threshold=None,
                class_names=S2_NAMES, metrics=metrics["baseline"]["stage2"])
    log.info("Saved bundles to %s and reports to %s (%.1f min)", out_dir, run_dir, (time.time() - t_start) / 60)

    try:
        from src.training.plots import make_plots
        make_plots(metrics, history, run_dir)
    except Exception as exc:  # plotting must never fail a training run
        log.warning("plotting skipped: %s", exc)


if __name__ == "__main__":
    main()
