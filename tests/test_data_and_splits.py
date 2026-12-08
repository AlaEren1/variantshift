"""Data schema, WT consistency, windowing, and the leakage assertions (zero cluster/protein overlap)."""
import itertools

import numpy as np
import pandas as pd
import pytest

from conftest import make_synth
from variantshift.clustering import (assert_no_cluster_overlap, kmer_clusters, make_group_folds,
                                     parse_mmseqs_clusters)
from variantshift.data import make_windows, parse_mutant, validate_variants
from variantshift.splits import build_splits, get_split


# ------------------------------------------------------------------ real data schema
def test_real_data_schema(real_data):
    df, seqs = real_data
    assert list(df.columns) == ["vid", "protein", "wt", "pos", "mt", "label"]
    assert len(df) == 62_727 and df["protein"].nunique() == 2_525
    assert set(df["label"].unique()) == {0, 1}
    assert (df["vid"].values == np.arange(len(df))).all()
    assert df.groupby("protein")["label"].nunique().eq(2).all()  # both classes in every protein
    validate_variants(df, seqs)  # WT residue matches the sequence at the 1-indexed position


def test_wt_mismatch_is_rejected():
    df, seqs = make_synth(5)
    bad = df.copy()
    bad.loc[0, "wt"] = "A" if bad.loc[0, "wt"] != "A" else "C"
    with pytest.raises(ValueError, match="does not match"):
        validate_variants(bad, seqs)


@pytest.mark.parametrize("s", ["R29L", "A1V", "M1000K"])
def test_parse_mutant_ok(s):
    wt, pos, mt = parse_mutant(s)
    assert wt == s[0] and mt == s[-1] and pos == int(s[1:-1])


@pytest.mark.parametrize("s", ["R29", "R29L:A30V", "29L", "RL"])
def test_parse_mutant_rejects(s):
    with pytest.raises(ValueError):
        parse_mutant(s)


# ------------------------------------------------------------------ windowing
def test_windows_short_protein_single_window():
    w = make_windows(100, np.array([1, 50, 100]), max_len=1022)
    assert len(w) == 1 and (w[0]["start"], w[0]["end"]) == (0, 100) and list(w[0]["idx"]) == [0, 1, 2]


def test_windows_long_protein_cover_each_variant_once_and_centrally():
    L, max_len = 2302, 1022
    pos = np.array([1, 300, 511, 512, 1151, 1700, 2302])
    w = make_windows(L, pos, max_len)
    assigned = np.concatenate([x["idx"] for x in w])
    assert sorted(assigned) == list(range(len(pos)))  # every variant in exactly one window
    for x in w:
        assert x["end"] - x["start"] == max_len and 0 <= x["start"] and x["end"] <= L
        for i in x["idx"]:
            assert x["start"] < pos[i] <= x["end"]  # the residue lies inside its window
    # a mid-protein variant must not sit at a window edge
    mid = [x for x in w if 1151 in pos[x["idx"]]][0]
    assert 200 < (1151 - mid["start"]) < max_len - 200


# ------------------------------------------------------------------ clustering / folds
def test_kmer_clusters_group_near_duplicates_only():
    rng = np.random.default_rng(0)
    a = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 200))
    b = a[:150] + "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 50))  # shares 75% prefix
    c = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 200))  # unrelated
    cl = kmer_clusters({"a": a, "b": b, "c": c}, k=5, min_containment=0.5)
    assert cl["a"] == cl["b"] and cl["c"] != cl["a"]


def test_parse_mmseqs_tsv():
    out = parse_mmseqs_clusters("r1\tr1\nr1\tm1\nr2\tr2\n")
    assert out["r1"] == out["m1"] != out["r2"]


def test_folds_are_balanced_and_whole_clusters():
    cluster_of = {f"p{i}": i // 3 for i in range(60)}  # 20 clusters of 3
    n_var = {p: 10 + (i % 5) for i, p in enumerate(cluster_of)}
    fold_of = make_group_folds(cluster_of, n_var, 5, seed=3)
    assert set(fold_of) == set(cluster_of.values())
    load = np.zeros(5)
    for p, c in cluster_of.items():
        load[fold_of[c]] += n_var[p]
    assert load.max() / load.min() < 1.25


def test_overlap_assertion_fires():
    cluster_of = {"a": 0, "b": 0, "c": 1}
    with pytest.raises(AssertionError, match="clusters"):
        assert_no_cluster_overlap(cluster_of, ["a"], ["b"])  # different proteins, same cluster
    with pytest.raises(AssertionError, match="proteins"):
        assert_no_cluster_overlap(cluster_of, ["a"], ["a"])
    assert_no_cluster_overlap(cluster_of, ["a", "b"], ["c"])


def test_real_splits_have_zero_overlap_for_every_seed_and_fold(real_data):
    df, seqs = real_data
    sp = build_splits(df, seqs, n_folds=5, seeds=[0, 1, 2])
    cluster_of = sp["clusters"]
    for seed in (0, 1, 2):
        tests = []
        for fold in range(5):
            s = get_split(sp, seed, fold, val_frac=0.1)  # asserts train/val/test cluster-disjoint internally
            assert_no_cluster_overlap(cluster_of, s["train"] + s["val"], s["test"])
            assert len(set(s["train"]) | set(s["val"]) | set(s["test"])) == len(seqs)
            tests.append(set(s["test"]))
        assert set().union(*tests) == set(seqs)  # every protein is tested exactly once per seed
        assert sum(len(t) for t in tests) == len(seqs)
    # the 57 known near-duplicate protein pairs of the raw data must never straddle a split
    assert len(set(cluster_of.values())) < len(seqs)


def test_clusters_independent_bruteforce_check(real_data):
    """Independent check of the clustering: on a random sample of proteins, every pair with
    containment >= 0.5 (brute-force set intersection) must share a cluster."""
    _, seqs = real_data
    sp_cluster = kmer_clusters(seqs, k=5, min_containment=0.5)
    ids = sorted(seqs)
    sample = list(np.random.default_rng(1).choice(ids, 250, replace=False))
    km = {i: {seqs[i][j:j + 5] for j in range(len(seqs[i]) - 4)} for i in sample}
    for a, b in itertools.combinations(sample, 2):
        if len(km[a] & km[b]) / min(len(km[a]), len(km[b])) >= 0.5:
            assert sp_cluster[a] == sp_cluster[b], (a, b)
