"""Metric edge cases, loss invariances, and ACMG constants."""
import numpy as np
import pandas as pd
import pytest
import torch

from variantshift import acmg
from variantshift.losses import bce_loss, combined_loss, within_protein_rank_loss
from variantshift.metrics import (auroc, bootstrap_within_gene, cluster_bootstrap, ece, paired_within_gene_diff,
                                  per_protein_auroc, within_gene_summary)


# ------------------------------------------------------------------ metrics
def test_auroc_single_class_is_nan_not_crash():
    assert np.isnan(auroc(np.ones(5), np.arange(5)))


def test_constant_score_is_exactly_half():
    y = np.array([0, 1] * 50)
    assert auroc(y, np.full(100, 0.37)) == 0.5


def _gene_confounded(n_genes=60, per_gene=12, seed=0):
    """Gene prior carries ALL pooled signal; within each gene the score is pure noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_genes):
        prior = rng.choice([0.1, 0.9])
        for _ in range(per_gene):
            y = int(rng.random() < prior)
            rows.append(dict(protein=f"g{g}", cluster=g, label=y, score=prior + 0.01 * rng.standard_normal()))
    d = pd.DataFrame(rows)
    return d


def test_pooled_auroc_inflated_by_gene_prior_but_within_gene_is_chance():
    d = _gene_confounded()
    assert auroc(d["label"], d["score"]) > 0.8  # looks great pooled
    w = within_gene_summary(d, "score", min_per_class=2)
    assert abs(w["within_auroc"] - 0.5) < 0.1  # chance within genes: this is the project's core caveat


def test_per_protein_eligibility_filter():
    d = pd.DataFrame(dict(protein=["a"] * 6 + ["b"] * 4, cluster=[0] * 6 + [1] * 4,
                          label=[0, 0, 0, 1, 1, 1, 0, 1, 1, 1], score=np.arange(10.0)))
    assert list(per_protein_auroc(d, "score", min_per_class=3)["protein"]) == ["a"]
    assert set(per_protein_auroc(d, "score", min_per_class=1)["protein"]) == {"a", "b"}


def test_cluster_bootstrap_reproducible_and_covers_point():
    d = _gene_confounded().reset_index(drop=True)
    f = lambda x: auroc(x["label"], x["score"])
    a = cluster_bootstrap(d, f, n_boot=100, seed=5)
    b = cluster_bootstrap(d, f, n_boot=100, seed=5)
    assert a == b and a["lo"] <= a["point"] <= a["hi"]


def test_paired_difference_of_identical_scores_is_zero():
    d = _gene_confounded()
    pt = per_protein_auroc(d, "score", 2)
    r = paired_within_gene_diff(pt, pt, n_boot=50)
    assert r["point"] == 0 and r["lo"] == 0 and r["hi"] == 0


def test_ece_perfectly_calibrated_is_small():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    assert ece(y, p) < 0.02


# ------------------------------------------------------------------ losses
def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    prot = torch.tensor([0] * 6 + [1] * 5 + [2] * 4)
    y = torch.tensor([1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1], dtype=torch.float32)
    s = torch.randn(15, generator=g)
    return s, y, prot


def test_rank_loss_is_invariant_to_per_protein_offsets_but_bce_is_not():
    s, y, prot = _batch()
    offsets = torch.tensor([3.0, -2.0, 5.0])[prot]
    assert torch.allclose(within_protein_rank_loss(s, y, prot), within_protein_rank_loss(s + offsets, y, prot), atol=1e-6)
    assert not torch.allclose(bce_loss(s, y, prot), bce_loss(s + offsets, y, prot), atol=1e-3)


def test_rank_loss_zero_graph_when_no_pairs_and_decreases_with_separation():
    s = torch.randn(4, requires_grad=True)
    y = torch.ones(4)
    l = within_protein_rank_loss(s, y, torch.zeros(4, dtype=torch.long))
    assert l.item() == 0.0
    l.backward()  # must not raise
    s2, y2, p2 = _batch()
    sep = s2 + 4 * (2 * y2 - 1)  # push pathogenic up, benign down
    assert within_protein_rank_loss(sep, y2, p2) < within_protein_rank_loss(s2, y2, p2)


def test_gene_balanced_bce_equalises_protein_weight():
    s = torch.zeros(5)
    y = torch.tensor([1., 1., 1., 1., 0.])
    prot = torch.tensor([0, 0, 0, 0, 1])
    plain = bce_loss(s, y, prot)
    bal = bce_loss(s, y, prot, gene_balanced=True)
    assert abs(plain.item() - np.log(2)) < 1e-6 and abs(bal.item() - np.log(2)) < 1e-6  # s=0 -> same per-sample loss
    s = torch.tensor([5., 5., 5., 5., 5.])  # wrong only for the lone protein-1 variant
    assert bce_loss(s, y, prot, gene_balanced=True) > bce_loss(s, y, prot)


def test_combined_loss_dispatch():
    s, y, prot = _batch()
    for k in ("bce", "gene_bce", "rank", "bce+rank"):
        assert torch.isfinite(combined_loss(k, s, y, prot))
    with pytest.raises(ValueError):
        combined_loss("nope", s, y, prot)


# ------------------------------------------------------------------ ACMG
def test_constants_match_pejaver_table1():
    assert acmg.PRIOR == 0.0441 and acmg.C_VERY_STRONG == 1124
    for lv, table in dict(supporting=2.406, moderate=5.790, strong=33.53, very_strong=1124).items():
        assert acmg.lr_target(lv) == pytest.approx(table, rel=2e-3)


def test_posterior_formula_reproduces_table1_posteriors():
    for lv, post in dict(supporting=0.0999, moderate=0.2108, strong=0.6073, very_strong=0.9811).items():
        assert acmg.posterior_from_lr(acmg.lr_target(lv)) == pytest.approx(post, abs=1.5e-3)


def _scored(n=6000, sep=2.0, seed=0, n_clusters=120):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = rng.standard_normal(n) + sep * y
    return pd.DataFrame(dict(label=y, score=s, cluster=rng.integers(0, n_clusters, n), protein="p"))


def test_thresholds_monotone_and_levels_do_not_overlap():
    d = _scored()
    thr = acmg.calibrate_thresholds(d, "score", window=200, n_boot=30)
    p = [thr["path"][lv] for lv in acmg.LEVELS if thr["path"][lv] is not None]
    assert p == sorted(p)  # stronger evidence needs a higher score
    b = [thr["benign"][lv] for lv in acmg.LEVELS if thr["benign"][lv] is not None]
    assert b == sorted(b, reverse=True)  # stronger benign evidence needs a lower score
    assert thr["path"]["supporting"] is not None and thr["benign"]["supporting"] is not None
    lv = acmg.assign_levels(d["score"].to_numpy(), thr)
    assert set(lv) <= {"none"} | {f"PP3_{x}" for x in acmg.LEVELS} | {f"BP4_{x}" for x in acmg.LEVELS}
    assert (lv[d["score"] > d["score"].quantile(0.99)] != "none").all()


def test_uninformative_score_earns_no_evidence():
    d = _scored(sep=0.0)
    thr = acmg.calibrate_thresholds(d, "score", window=200, n_boot=30)
    assert all(v is None for v in thr["path"].values()) and all(v is None for v in thr["benign"].values())


def test_evaluate_levels_known_case():
    # 'PP3_strong' holds 10 pathogenic and 1 benign of 100/100 -> LR+ = (10.5/100)/(1.5/100) = 7
    labels = np.array([1] * 100 + [0] * 100)
    levels = np.array(["none"] * 200, dtype=object)
    levels[:10] = "PP3_strong"
    levels[100] = "PP3_strong"
    df = pd.DataFrame(dict(label=labels, cluster=np.arange(200) % 20))
    r = acmg.evaluate_levels(df, levels, n_boot=50).iloc[0]
    assert r["observed_lr"] == pytest.approx(7.0, rel=1e-6) and not r["meets_nominal"]  # 7 < 33.5


def test_method_reaching_no_level_is_reported_explicitly_not_dropped():
    df = pd.DataFrame(dict(label=np.array([0, 1] * 50), cluster=np.arange(100) % 10))
    r = acmg.evaluate_levels(df, np.array(["none"] * 100, dtype=object), n_boot=10)
    assert list(r["level"]) == ["none_reached"] and r["n"].iloc[0] == 0 and not r["meets_nominal"].iloc[0]


@pytest.mark.parametrize("capability,expected", [((7, 0), "fp16"), ((7, 5), "fp16"), ((8, 0), "bf16"), ((8, 9), "bf16")])
def test_pick_precision_uses_native_bf16_only(monkeypatch, capability, expected):
    """T4 (7.5) reports is_bf16_supported()==True via emulation; it must still get fp16."""
    from variantshift.utils import pick_precision

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    assert pick_precision("cuda") == expected
    assert pick_precision("cpu") == "fp32"
