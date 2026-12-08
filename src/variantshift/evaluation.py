"""Aggregate per-fold predictions into the reported tables. Every number comes from preds.csv files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import acmg
from .metrics import (auprc, auroc, bootstrap_within_gene, cluster_bootstrap, paired_within_gene_diff,
                      per_protein_auroc)


def load_method(run_dir: str | Path, method: str, n_expected: int | None = None) -> dict[str, pd.DataFrame]:
    """seed -> DataFrame(vid, protein, label, score, fold). Fold-independent methods live in 'all/'.
    Raises if any seed does not cover each variant exactly once (incomplete or duplicated runs)."""
    root = Path(run_dir) / method
    out: dict[str, pd.DataFrame] = {}
    if (root / "all" / "preds.csv").exists():
        d = pd.read_csv(root / "all" / "preds.csv")
        d["fold"] = -1
        out["all"] = d[["vid", "protein", "label", "score", "fold"]]
    for sd in sorted(root.glob("seed*")):
        files = sorted(sd.glob("fold*/preds.csv"))
        if not files:
            continue
        d = pd.concat([pd.read_csv(f).assign(fold=int(f.parent.name[4:])) for f in files], ignore_index=True)
        out[sd.name[4:]] = d[["vid", "protein", "label", "score", "fold"]]
    for k, d in out.items():
        if d["vid"].duplicated().any():
            raise ValueError(f"{method} seed {k}: duplicated vids")
        if n_expected is not None and len(d) != n_expected:
            raise ValueError(f"{method} seed {k}: {len(d)} predictions, expected {n_expected} (incomplete run?)")
    return out


def _wide(per_seed: dict[str, pd.DataFrame], cluster_of: dict) -> pd.DataFrame:
    keys = sorted(per_seed)
    base = per_seed[keys[0]].set_index("vid")[["protein", "label"]].copy()
    for k in keys:
        base[f"s_{k}"] = per_seed[k].set_index("vid")["score"].reindex(base.index)
        base[f"f_{k}"] = per_seed[k].set_index("vid")["fold"].reindex(base.index)
    base["cluster"] = base["protein"].map(cluster_of)
    return base.reset_index()


def _score_cols(w: pd.DataFrame) -> list[str]:
    return [c for c in w.columns if c.startswith("s_")]


def fold_auc(d: pd.DataFrame, score_col: str, fold_col: str) -> float:
    """Pooled AUROC computed WITHIN each held-out fold, then averaged over folds.

    Why not concatenate out-of-fold predictions and compute one AUROC? Each fold has its own model
    (own score scale/offset), so the concatenation adds a between-fold signal: a constant predictor
    whose constant is the training prevalence of its fold scores far from 0.5 (seen in the smoke run:
    0.376). Within-fold averaging makes such a null exactly 0.5."""
    vals = [auroc(g["label"].values, g[score_col].values) for _, g in d.groupby(fold_col)]
    return float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")


def summarize_method(per_seed: dict[str, pd.DataFrame], cluster_of: dict, n_boot: int, min_per_class: int) -> dict:
    w = _wide(per_seed, cluster_of)
    cols = _score_cols(w)
    fcols = ["f_" + c[2:] for c in cols]
    seed_pooled = [fold_auc(w, c, f) for c, f in zip(cols, fcols)]
    seed_concat = [auroc(w["label"].values, w[c].values) for c in cols]
    seed_pr = [auprc(w["label"].values, w[c].values) for c in cols]
    pooled_ci = cluster_bootstrap(w, lambda d: float(np.mean([fold_auc(d, c, f) for c, f in zip(cols, fcols)])), n_boot)
    pts = []
    for c in cols:
        pt = per_protein_auroc(w.assign(score=w[c]), "score", min_per_class)
        pts.append(pt.set_index("protein")["auc"].rename(c))
        meta = pt.set_index("protein")[["cluster", "n"]]
    pt_mean = pd.concat(pts, axis=1).mean(axis=1).rename("auc").to_frame().join(meta).reset_index()
    within_ci = bootstrap_within_gene(pt_mean, n_boot)
    return dict(
        n_seeds=len(cols), pooled_auroc=float(np.mean(seed_pooled)), pooled_auroc_concat=float(np.mean(seed_concat)), pooled_auroc_seed_sd=float(np.std(seed_pooled, ddof=1)) if len(cols) > 1 else float("nan"),
        pooled_lo=pooled_ci["lo"], pooled_hi=pooled_ci["hi"], pooled_auprc=float(np.mean(seed_pr)),
        within_auroc=within_ci["point"], within_lo=within_ci["lo"], within_hi=within_ci["hi"],
        within_auroc_seed_sd=float(np.std([p.mean() for p in pts], ddof=1)) if len(pts) > 1 else float("nan"),
        n_genes=int(len(pt_mean)), within_weighted=float(np.average(pt_mean["auc"], weights=pt_mean["n"])),
    ), pt_mean


def paired_diff(per_seed_a, per_seed_b, cluster_of, n_boot: int, min_per_class: int, pt_a=None, pt_b=None) -> dict:
    """A - B: fold-wise pooled AUROC difference and within-gene AUROC difference, paired cluster bootstrap.
    Each side keeps its own seeds and fold assignment; rows are paired by variant id."""
    wa, wb = _wide(per_seed_a, cluster_of), _wide(per_seed_b, cluster_of)
    ren = lambda w, tag: w.rename(columns={c: f"{tag}{c}" for c in w.columns if c[:2] in ("s_", "f_")})
    ra, rb = ren(wa, "A"), ren(wb, "B")
    m = ra.merge(rb[["vid"] + [c for c in rb.columns if c[:3] in ("As_", "Af_", "Bs_", "Bf_")]], on="vid")
    ka = [c[3:] for c in ra.columns if c.startswith("As_")]
    kb = [c[3:] for c in rb.columns if c.startswith("Bs_")]

    def stat(d):
        a = np.mean([fold_auc(d, f"As_{k}", f"Af_{k}") for k in ka])
        b = np.mean([fold_auc(d, f"Bs_{k}", f"Bf_{k}") for k in kb])
        return float(a - b)

    pooled = cluster_bootstrap(m, stat, n_boot)
    within = paired_within_gene_diff(pt_a, pt_b, n_boot)
    return dict(pooled_diff=pooled["point"], pooled_diff_lo=pooled["lo"], pooled_diff_hi=pooled["hi"],
                within_diff=within["point"], within_diff_lo=within["lo"], within_diff_hi=within["hi"],
                within_n_genes=within["n_genes"])


def acmg_transfer(per_seed: dict[str, pd.DataFrame], cluster_of: dict, n_boot: int, window: int, seed0: str | None = None,
                  scale_tag: str = "") -> pd.DataFrame:
    """Evidence-strength transfer to unseen clusters, using the first available seed.

    cross-fold : thresholds fit on the out-of-fold scores of the OTHER folds, applied to the held-out fold.
    in-sample  : thresholds fit on ALL out-of-fold scores and evaluated on the same variants
                 (optimistic; isolates selection optimism of the threshold fit, NOT model over-fit,
                 because model scores themselves are always out-of-fold here).
    Score direction: higher = more pathogenic."""
    key = seed0 or sorted(per_seed)[0]
    d = per_seed[key].copy()
    d["cluster"] = d["protein"].map(cluster_of)
    d = d.reset_index(drop=True)
    rows = []
    if (d["fold"] == -1).all():  # fold-independent method: emulate folds by cluster hash
        d["fold"] = d["cluster"] % 5
    levels = np.full(len(d), "none", dtype=object)
    for k in sorted(d["fold"].unique()):
        tr, te = d[d["fold"] != k], d[d["fold"] == k]
        thr = acmg.calibrate_thresholds(tr, "score", window=window, n_boot=n_boot, seed=int(k) + 1)
        levels[te.index.values] = acmg.assign_levels(te["score"].to_numpy(), thr)
    cross = acmg.evaluate_levels(d, levels, n_boot=n_boot).assign(calibration="cross_fold" + scale_tag)
    thr_all = acmg.calibrate_thresholds(d, "score", window=window, n_boot=n_boot, seed=99)
    ins = acmg.evaluate_levels(d, acmg.assign_levels(d["score"].to_numpy(), thr_all), n_boot=n_boot).assign(calibration="in_sample" + scale_tag)
    return pd.concat([cross, ins], ignore_index=True)


def acmg_own_model(run_dir: str | Path, method: str, seed: str, cluster_of: dict, n_boot: int, window: int) -> pd.DataFrame:
    """PRIMARY ACMG analysis for fold-trained models. For every fold, thresholds are fitted on the
    validation-slice predictions of THAT SAME model (saved at its best epoch, from clusters disjoint from both
    its training and its test clusters) and applied to that fold's test predictions. This keeps each model on
    one score scale; calibrating on other folds' models mixes scales (a bias that would hit the ranking-trained
    model hardest because its score offset is unconstrained)."""
    root = Path(run_dir) / method / f"seed{seed}"
    levels_all, test_all, n_cal = [], [], []
    for fd in sorted(root.glob("fold*")):
        val, test = pd.read_csv(fd / "val_preds.csv"), pd.read_csv(fd / "preds.csv")
        val["cluster"] = val["protein"].map(cluster_of)
        thr = acmg.calibrate_thresholds(val, "score", window=window, n_boot=n_boot, seed=int(fd.name[4:]) + 1)
        levels_all.append(acmg.assign_levels(test["score"].to_numpy(), thr))
        test_all.append(test)
        n_cal.append(len(val))
    test = pd.concat(test_all, ignore_index=True)
    test["cluster"] = test["protein"].map(cluster_of)
    out = acmg.evaluate_levels(test, np.concatenate(levels_all), n_boot=n_boot)
    return out.assign(calibration="own_model_val", n_cal_per_fold_mean=float(np.mean(n_cal)))
