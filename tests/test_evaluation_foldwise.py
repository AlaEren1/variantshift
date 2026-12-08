"""Regression test for the smoke-run finding: concatenating out-of-fold predictions inflates or deflates
pooled AUROC through between-fold score offsets (a per-fold constant scored 0.376, not 0.5)."""
import numpy as np
import pandas as pd

from variantshift.evaluation import fold_auc, summarize_method


def _null_per_fold_constants(seed=0):
    """3 folds with different pathogenic prevalence; the 'model' predicts each fold's training prevalence,
    i.e. a constant that is LOWER in the folds that are richer in pathogenic variants (as for a real null)."""
    rng = np.random.default_rng(seed)
    rows, cluster_of, vid = [], {}, 0
    for fold, prevalence in enumerate([0.25, 0.5, 0.75]):
        const = 1.0 - prevalence  # training prevalence is the complement when the total is fixed
        for g in range(12):
            prot = f"f{fold}g{g}"
            cluster_of[prot] = fold * 100 + g
            y = np.array([1] * 5 + [0] * 5)
            rng.shuffle(y)
            for label in y:
                # make fold prevalence differ by dropping some of the minority class
                if (prevalence < 0.5 and label == 1 and rng.random() < 0.6) or (prevalence > 0.5 and label == 0 and rng.random() < 0.6):
                    continue
                rows.append(dict(vid=vid, protein=prot, label=int(label), score=const, fold=fold))
                vid += 1
    return pd.DataFrame(rows), cluster_of


def test_fold_auc_makes_per_fold_constant_null_exactly_half_but_concat_does_not():
    df, cluster_of = _null_per_fold_constants()
    w = df.assign(cluster=df["protein"].map(cluster_of))
    assert fold_auc(w, "score", "fold") == 0.5
    from variantshift.metrics import auroc
    assert abs(auroc(w["label"].values, w["score"].values) - 0.5) > 0.05  # the artifact is real and sizeable


def test_summarize_method_reports_foldwise_primary_and_concat_secondary():
    df, cluster_of = _null_per_fold_constants()
    summ, _ = summarize_method({"0": df}, cluster_of, n_boot=30, min_per_class=2)
    assert summ["pooled_auroc"] == 0.5 and summ["within_auroc"] == 0.5
    assert abs(summ["pooled_auroc_concat"] - 0.5) > 0.05
    assert summ["pooled_lo"] <= 0.5 <= summ["pooled_hi"]


def test_acmg_own_model_calibrates_each_fold_on_its_own_score_scale(tmp_path):
    from variantshift.evaluation import acmg_own_model

    rng = np.random.default_rng(0)
    cluster_of, run = {}, tmp_path / "m" / "seed0"
    for fold, shift in enumerate([0.0, 100.0, -50.0]):  # each fold's model has a wildly different score offset
        def make(tag, n):
            rows = []
            for i in range(n):
                prot = f"{tag}{fold}_{i % 40}"
                cluster_of[prot] = hash((tag, fold, i % 40)) % 10_000_000
                y = int(rng.integers(0, 2))
                rows.append(dict(vid=len(rows), protein=prot, label=y, score=shift + rng.standard_normal() + 2.5 * y, fold=fold))
            return pd.DataFrame(rows)
        fd = run / f"fold{fold}"; fd.mkdir(parents=True)
        make("v", 800).to_csv(fd / "val_preds.csv", index=False); make("t", 800).to_csv(fd / "preds.csv", index=False)
    r = acmg_own_model(tmp_path, "m", "0", cluster_of, n_boot=20, window=100)
    assert set(r["calibration"]) == {"own_model_val"} and r["n_cal_per_fold_mean"].iloc[0] == 800
    sup = r[r["level"] == "PP3_supporting"].iloc[0]
    assert sup["n"] > 50 and sup["meets_nominal"]  # same scale per fold -> strong signal reaches the nominal LR+
