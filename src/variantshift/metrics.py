"""Pooled and within-gene metrics with cluster-level bootstrap.

Why cluster bootstrap: variants of one protein (and of homologous proteins) are correlated, so
resampling *variants* gives intervals that are too narrow. We resample homology clusters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def auprc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, s))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error (equal-width bins). NOTE: on this near-balanced benchmark
    it is not clinical calibration (prior differs from the clinical prior)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    err = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            err += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(err)


def per_protein_auroc(df: pd.DataFrame, score: str, min_per_class: int = 3) -> pd.DataFrame:
    """One row per eligible protein: auc, n_pos, n_neg, n, cluster. Eligible = at least
    `min_per_class` variants of *each* class (otherwise the per-gene AUROC is too coarse)."""
    rows = []
    for prot, g in df.groupby("protein", sort=True):
        n_pos, n_neg = int(g["label"].sum()), int((1 - g["label"]).sum())
        if n_pos >= min_per_class and n_neg >= min_per_class:
            rows.append(
                dict(protein=prot, cluster=g["cluster"].iloc[0], n_pos=n_pos, n_neg=n_neg,
                     n=len(g), auc=auroc(g["label"].values, g[score].values))
            )
    return pd.DataFrame(rows, columns=["protein", "cluster", "n_pos", "n_neg", "n", "auc"])


def within_gene_summary(df: pd.DataFrame, score: str, min_per_class: int = 3) -> dict:
    pt = per_protein_auroc(df, score, min_per_class)
    if pt.empty:
        return dict(within_auroc=float("nan"), within_auroc_weighted=float("nan"), n_genes=0)
    return dict(
        within_auroc=float(pt["auc"].mean()),
        within_auroc_weighted=float(np.average(pt["auc"], weights=pt["n"])),
        n_genes=int(len(pt)),
    )


def cluster_bootstrap(
    df: pd.DataFrame,
    stat_fn,
    n_boot: int = 500,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Resample clusters (df['cluster']) with replacement; `stat_fn(df_resampled) -> float`.
    Returns point estimate (on the full df), percentile CI, and the number of finite replicates."""
    rng = np.random.default_rng(seed)
    groups = {c: g.index.values for c, g in df.groupby("cluster")}
    keys = np.array(list(groups))
    point = stat_fn(df)
    reps = []
    for _ in range(n_boot):
        pick = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([groups[c] for c in pick])
        v = stat_fn(df.loc[idx])
        if np.isfinite(v):
            reps.append(v)
    reps = np.array(reps)
    if len(reps) == 0:
        return dict(point=point, lo=float("nan"), hi=float("nan"), n_valid=0)
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return dict(point=float(point), lo=float(lo), hi=float(hi), n_valid=int(len(reps)))


def bootstrap_within_gene(
    pt: pd.DataFrame, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> dict:
    """Cluster bootstrap of the mean per-protein AUROC. The per-protein AUROCs do not depend on
    the resample, so we resample the *per-protein table* by cluster (cheap, exact)."""
    rng = np.random.default_rng(seed)
    groups = {c: g["auc"].values for c, g in pt.groupby("cluster")}
    keys = np.array(list(groups))
    reps = []
    for _ in range(n_boot):
        pick = rng.choice(keys, size=len(keys), replace=True)
        reps.append(np.concatenate([groups[c] for c in pick]).mean())
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return dict(point=float(pt["auc"].mean()), lo=float(lo), hi=float(hi))


def paired_within_gene_diff(
    pt_a: pd.DataFrame, pt_b: pd.DataFrame, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> dict:
    """Paired cluster-bootstrap CI of mean(auc_a - auc_b) over proteins eligible in both."""
    m = pt_a.merge(pt_b[["protein", "auc"]], on="protein", suffixes=("_a", "_b"))
    m["auc"] = m["auc_a"] - m["auc_b"]
    out = bootstrap_within_gene(m[["protein", "cluster", "auc"]], n_boot, seed, alpha)
    out["n_genes"] = int(len(m))
    return out
