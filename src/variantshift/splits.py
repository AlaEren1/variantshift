"""Seeded grouped-CV splits over homology clusters, serialised to JSON."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .clustering import assert_no_cluster_overlap, kmer_clusters, make_group_folds, mmseqs_clusters


def build_splits(
    variants: pd.DataFrame,
    seqs: dict[str, str],
    n_folds: int,
    seeds: list[int],
    cluster_method: str = "kmer",
    kmer_k: int = 5,
    min_containment: float = 0.5,
    mmseqs_min_seq_id: float = 0.3,
) -> dict:
    if cluster_method == "kmer":
        cluster_of = kmer_clusters(seqs, k=kmer_k, min_containment=min_containment)
    elif cluster_method == "mmseqs":
        cluster_of = mmseqs_clusters(seqs, min_seq_id=mmseqs_min_seq_id)
    else:
        raise ValueError(cluster_method)
    n_var = variants.groupby("protein").size().to_dict()
    folds = {}
    for s in seeds:
        fold_of_cluster = make_group_folds(cluster_of, n_var, n_folds, seed=s)
        folds[str(s)] = {p: fold_of_cluster[c] for p, c in cluster_of.items()}
    return {
        "cluster_method": cluster_method,
        "n_folds": n_folds,
        "clusters": cluster_of,
        "folds": folds,
    }


def save_splits(splits: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(splits, f)


def load_splits(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_split(splits: dict, seed: int, fold: int, val_frac: float = 0.1) -> dict[str, list[str]]:
    """train / val / test protein lists for one (seed, fold).

    `val` is a cluster-level slice of the training proteins, used only for epoch selection
    (best.pt) so the held-out test fold is never used for model selection.
    """
    fold_of = splits["folds"][str(seed)]
    cluster_of = splits["clusters"]
    test = sorted(p for p, f in fold_of.items() if f == fold)
    train_all = sorted(p for p, f in fold_of.items() if f != fold)
    train_clusters = sorted({cluster_of[p] for p in train_all})
    rng = np.random.default_rng(10_000 + 100 * seed + fold)
    n_val = max(1, int(round(val_frac * len(train_clusters)))) if val_frac > 0 else 0
    val_clusters = set(rng.choice(train_clusters, size=n_val, replace=False).tolist()) if n_val else set()
    val = [p for p in train_all if cluster_of[p] in val_clusters]
    train = [p for p in train_all if cluster_of[p] not in val_clusters]
    assert_no_cluster_overlap(cluster_of, train, test)
    assert_no_cluster_overlap(cluster_of, train, val)
    assert_no_cluster_overlap(cluster_of, val, test)
    return {"train": train, "val": val, "test": test}
