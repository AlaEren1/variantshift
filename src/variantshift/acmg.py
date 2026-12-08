"""ACMG/AMP PP3/BP4 evidence strength from a continuous score (simplified Pejaver-style).

Constants are from Pejaver et al. 2022, AJHG 109:2163 (PMC9748256), Table 1 and Eq. 3-9, as read
by a fetch of the paper text (supplement NOT read):
  prior P(Path) = 0.0441;  c = 1124 (very strong);  LR+ for a single line of evidence =
  c^(1/8) supporting, c^(1/4) moderate, c^(1/2) strong, c very strong;
  posterior = lr*P / ((lr-1)*P + 1);  pathogenic threshold = smallest score tau such that the
  one-sided 95% bootstrap lower bound of lr+(s) >= target for all s >= tau (benign: mirrored).

THIS IS A SIMPLIFIED RE-IMPLEMENTATION, NOT A REPRODUCTION. Differences: (1) no gnomAD reference
set, so the paper's window rule (>=100 variants and >=3% of gnomAD variants) is replaced by a fixed
k-nearest-rank window; (2) the bootstrap resamples homology clusters (the paper's unit is
unreported in the text I read); (3) the benchmark prior (~51% pathogenic) is not the clinical
prior, but lr+ is a ratio of class-conditional densities and does not depend on the prior.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRIOR = 0.0441
C_VERY_STRONG = 1124.0
LEVELS = ("supporting", "moderate", "strong", "very_strong")
# exponent of c for one line of evidence
_EXP = {"supporting": 1 / 8, "moderate": 1 / 4, "strong": 1 / 2, "very_strong": 1.0}


def lr_target(level: str) -> float:
    return C_VERY_STRONG ** _EXP[level]


def posterior_from_lr(lr: float | np.ndarray, prior: float = PRIOR):
    return lr * prior / ((lr - 1.0) * prior + 1.0)


def local_lr(scores: np.ndarray, labels: np.ndarray, grid: np.ndarray, window: int) -> np.ndarray:
    """lr+(s) = [frac of pathogenic in window] / [frac of benign in window], with a +0.5
    pseudo-count. The window is the `window` variants nearest to s in score rank (centred)."""
    order = np.argsort(scores, kind="mergesort")
    s_sorted, y_sorted = scores[order], labels[order]
    n_pos, n_neg = max(int(y_sorted.sum()), 1), max(int((1 - y_sorted).sum()), 1)
    cum_pos = np.concatenate([[0], np.cumsum(y_sorted)])
    n = len(s_sorted)
    half = window // 2
    out = np.empty(len(grid))
    for i, g in enumerate(grid):
        c = int(np.searchsorted(s_sorted, g))
        lo, hi = max(0, c - half), min(n, c + half)
        if hi - lo < window:  # proportional rescue at the ends of the score range
            lo, hi = (0, min(n, window)) if lo == 0 else (max(0, n - window), n)
        p = cum_pos[hi] - cum_pos[lo]
        b = (hi - lo) - p
        out[i] = ((p + 0.5) / n_pos) / ((b + 0.5) / n_neg)
    return out


def calibrate_thresholds(
    df: pd.DataFrame,
    score: str = "score",
    n_grid: int = 200,
    window: int = 300,
    n_boot: int = 200,
    seed: int = 0,
    conf: float = 0.95,
) -> dict:
    """Fit thresholds on df (needs `label`, `cluster`, `score`; higher score = more pathogenic).
    Returns {'path': {level: tau or None}, 'benign': {level: tau or None}}."""
    rng = np.random.default_rng(seed)
    s, y = df[score].to_numpy(float), df["label"].to_numpy(int)
    grid = np.quantile(s, np.linspace(0.005, 0.995, n_grid))
    point = local_lr(s, y, grid, window)
    clusters = df["cluster"].to_numpy()
    idx_by = {c: np.where(clusters == c)[0] for c in np.unique(clusters)}
    keys = np.array(list(idx_by))
    boots = np.empty((n_boot, n_grid))
    for b in range(n_boot):
        pick = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([idx_by[c] for c in pick])
        boots[b] = local_lr(s[idx], y[idx], grid, window)
    lower = np.quantile(boots, 1 - conf, axis=0)  # one-sided lower bound of lr+
    upper = np.quantile(boots, conf, axis=0)  # one-sided upper bound (benign direction)
    path, ben = {}, {}
    for lv in LEVELS:
        t = lr_target(lv)
        ok = lower >= t  # need ok for ALL s >= tau
        tau = None
        for i in range(n_grid - 1, -1, -1):
            if ok[i]:
                tau = float(grid[i])
            else:
                break
        path[lv] = tau
        okb = upper <= 1.0 / t
        taub = None
        for i in range(n_grid):
            if okb[i]:
                taub = float(grid[i])
            else:
                break
        ben[lv] = taub
    return {"path": path, "benign": ben, "grid": grid.tolist(), "lr_point": point.tolist()}


def assign_levels(scores: np.ndarray, thr: dict) -> np.ndarray:
    """Return strings like 'PP3_strong', 'BP4_supporting', 'none'. Strongest level wins."""
    scores = np.asarray(scores)
    path = np.full(len(scores), "none", dtype=object)
    ben = np.full(len(scores), "none", dtype=object)
    for lv in LEVELS:  # weakest -> strongest so the stronger level overwrites
        t = thr["path"].get(lv)
        if t is not None:
            path[scores >= t] = f"PP3_{lv}"
        t = thr["benign"].get(lv)
        if t is not None:
            ben[scores <= t] = f"BP4_{lv}"
    # a score can only fall in both regions if the fitted thresholds cross; refuse to claim either
    both = (path != "none") & (ben != "none")
    out = np.where(path != "none", path, ben)
    out[both] = "none"
    return out


def evaluate_levels(df: pd.DataFrame, levels: np.ndarray, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Observed interval LR+ per assigned level on (held-out) df, with cluster-bootstrap 95% CI.
    PP3 levels: LR+ = P(level|path)/P(level|benign); BP4 levels use the reciprocal-direction
    quantity LR+ = P(level|path)/P(level|benign) (expected to be <= 1/target)."""
    d = df.assign(level=levels)
    n_pos, n_neg = max(int(d["label"].sum()), 1), max(int((1 - d["label"]).sum()), 1)
    rng = np.random.default_rng(seed)
    clusters = d["cluster"].to_numpy()
    idx_by = {c: np.where(clusters == c)[0] for c in np.unique(clusters)}
    keys = np.array(list(idx_by))
    lab = d["label"].to_numpy()
    lvl = d["level"].to_numpy()

    def lr_of(idx, level):
        m = lvl[idx] == level
        p = lab[idx][m].sum()
        b = m.sum() - p
        npos, nneg = max(lab[idx].sum(), 1), max((1 - lab[idx]).sum(), 1)
        return ((p + 0.5) / npos) / ((b + 0.5) / nneg)

    rows = []
    for level in sorted({l for l in lvl if l != "none"}):
        kind, lv = level.split("_", 1)
        nominal = lr_target(lv) if kind == "PP3" else 1.0 / lr_target(lv)
        point = lr_of(np.arange(len(d)), level)
        reps = []
        for _ in range(n_boot):
            pick = rng.choice(keys, size=len(keys), replace=True)
            reps.append(lr_of(np.concatenate([idx_by[c] for c in pick]), level))
        lo, hi = np.quantile(reps, [0.025, 0.975])
        meets = point >= nominal if kind == "PP3" else point <= nominal
        rows.append(dict(level=level, n=int((lvl == level).sum()), frac=float((lvl == level).mean()),
                         nominal_lr=nominal, observed_lr=float(point), lo=float(lo), hi=float(hi),
                         meets_nominal=bool(meets)))
    if not rows:  # reaching NO evidence level is a result, not an absence: report it explicitly
        rows.append(dict(level="none_reached", n=0, frac=0.0, nominal_lr=float("nan"), observed_lr=float("nan"),
                         lo=float("nan"), hi=float("nan"), meets_nominal=False))
    return pd.DataFrame(rows)
