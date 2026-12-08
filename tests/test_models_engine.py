"""Model shapes/alignment, LoRA scope, checkpoint round-trip + resume, determinism, baselines, evaluation.
Uses the tiny ESM-2 8M (downloaded once from Hugging Face) on CPU. Data are SYNTHETIC: these tests check
code behaviour, never produce results."""
import copy
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import TINY, make_synth
from variantshift.baselines import build_features, fit_predict_gbm, fit_predict_wt_only, zero_shot_llr
from variantshift.engine import predict, run_fingerprint, run_fold
from variantshift.evaluation import acmg_transfer, load_method, paired_diff, summarize_method
from variantshift.models import ESMVariantModel, build_windows, collate
from variantshift.splits import build_splits, get_split
from variantshift.utils import ConfigMismatch, read_jsonl

pytestmark = pytest.mark.slow

CFG = {
    "model": {"backbone": TINY, "lora": {"r": 4, "alpha": 8, "dropout": 0.0}, "freeze_backbone": False,
              "head": {"aa_dim": 8, "mlp_dim": 16, "dropout": 0.0, "use_llr": True, "use_hidden": True}},
    "data": {"max_tokens": 64},
    "train": {"epochs": 1, "batch_windows": 2, "eval_batch_windows": 4, "grad_accum": 1, "lr_lora": 2e-3, "lr_head": 5e-3,
              "weight_decay": 0.0, "warmup_frac": 0.1, "grad_clip": 1.0, "loss": "rank", "rank_weight": 1.0,
              "val_frac": 0.2, "num_workers": 0},
}


@pytest.fixture(scope="module")
def synth():
    df, seqs = make_synth(30, seed=1)
    sp = build_splits(df, seqs, 3, [0, 1])
    return df, seqs, sp


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return ESMVariantModel(TINY, CFG["model"]["lora"], CFG["model"]["head"])


def test_window_tokens_align_with_wt_residues_including_long_proteins(synth, model):
    df, seqs, _ = synth
    wins = build_windows(df, seqs, sorted(seqs), model.vocab, max_len=64)
    assert any(len(w["input_ids"]) == 66 for w in wins)  # long proteins were tiled (64 + cls + eos)
    inv = {v: k for k, v in model.vocab.aa.items()}
    seen = 0
    for w in wins:
        rows = df.loc[w["v_rows"]]
        for tok_pos, wt_id, (_, r) in zip(w["v_tok"], w["v_wt"], rows.iterrows()):
            assert w["input_ids"][tok_pos] == wt_id and inv[wt_id] == r["wt"]
            seen += 1
    assert seen == len(df)  # every variant lands in exactly one window


def test_head_starts_at_zero_shot_ranking(synth, model):
    df, seqs, _ = synth
    wins = build_windows(df, seqs, sorted(seqs)[:4], model.vocab, 64)
    b = collate(wins, model.vocab.pad)
    model.eval()
    with torch.no_grad():
        out = model(b)
    assert out["score"].shape == out["llr"].shape == b["y"].shape
    assert torch.allclose(out["score"], -out["llr"], atol=1e-5)  # zero-init head => score = -LLR


def test_only_lora_and_head_are_trainable(model):
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names and all(("lora_" in n) or n.startswith("head.") for n in names)
    assert not any("lm_head" in n for n in names)
    total = sum(p.numel() for p in model.parameters())
    assert model.n_trainable() < 0.2 * total


def test_frozen_backbone_trains_only_head():
    m = ESMVariantModel(TINY, None, CFG["model"]["head"])
    assert all(n.startswith("head.") for n, p in m.named_parameters() if p.requires_grad)


def test_checkpoint_roundtrip_and_key_mismatch(model):
    state = copy.deepcopy(model.trainable_state())
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(1.0)
    model.load_trainable(state)
    for k, v in model.trainable_state().items():
        assert torch.equal(v, state[k])
    bad = dict(state)
    bad.pop(next(iter(bad)))
    with pytest.raises(KeyError):
        model.load_trainable(bad)


def test_run_fold_end_to_end_resume_and_determinism(synth, tmp_path):
    df, seqs, sp = synth
    s = run_fold(CFG, df, seqs, sp, seed=0, fold=0, out_dir=tmp_path / "a", resume=True)
    d = tmp_path / "a"
    assert (d / "DONE.json").exists() and (d / "best.pt").exists() and (d / "last.pt").exists()
    preds = pd.read_csv(d / "preds.csv")
    test_prot = set(get_split(sp, 0, 0, 0.2)["test"])
    assert set(preds["protein"]) == test_prot and len(preds) == int(df["protein"].isin(test_prot).sum())
    assert preds["vid"].is_unique and np.isfinite(preds["score"]).all()
    log = read_jsonl(d / "log.jsonl")
    ep = [r for r in log if r.get("event") == "epoch"][0]
    assert {"train_loss", "val_pooled_auroc", "variants_per_s", "epoch_seconds", "peak_vram_gb"} <= set(ep)

    # determinism: same seed, fresh directory => identical predictions on CPU
    run_fold(CFG, df, seqs, sp, seed=0, fold=0, out_dir=tmp_path / "b", resume=True)
    pb = pd.read_csv(tmp_path / "b" / "preds.csv")
    assert np.allclose(preds["score"], pb["score"], atol=1e-5)

    # val predictions of the best epoch are saved and come from clusters disjoint from the test clusters
    val = pd.read_csv(d / "val_preds.csv")
    assert len(val) > 0 and set(val["protein"]).isdisjoint(test_prot) and np.isfinite(val["score"]).all()
    cl = sp["clusters"]
    assert {cl[p] for p in val["protein"]}.isdisjoint({cl[p] for p in test_prot})


def test_crash_resume_and_config_mismatch_refusal(synth, tmp_path):
    df, seqs, sp = synth
    cfg2 = copy.deepcopy(CFG); cfg2["train"]["epochs"] = 2
    crash = copy.deepcopy(cfg2); crash["train"]["_debug_stop_after_epoch"] = 0
    d = tmp_path / "c"
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_fold(crash, df, seqs, sp, seed=0, fold=0, out_dir=d)          # dies after epoch 0, last.pt written
    assert (d / "last.pt").exists() and not (d / "DONE.json").exists()
    run_fold(cfg2, df, seqs, sp, seed=0, fold=0, out_dir=d)               # same fingerprint -> resumes
    log = read_jsonl(d / "log.jsonl")
    assert any(r.get("event") == "resumed" and r["from_epoch"] == 1 for r in log)
    assert [r["epoch"] for r in log if r.get("event") == "epoch"] == [0, 1]  # epoch 0 not repeated
    n_before = len(log)
    run_fold(cfg2, df, seqs, sp, seed=0, fold=0, out_dir=d)               # completed fold is skipped, not retrained
    assert len(read_jsonl(d / "log.jsonl")) == n_before
    changed = copy.deepcopy(cfg2); changed["train"]["lr_head"] = 1e-3     # config changed after caching
    with pytest.raises(ConfigMismatch):
        run_fold(changed, df, seqs, sp, seed=0, fold=0, out_dir=d)
    # a partially-run directory is also protected
    d2 = tmp_path / "c2"
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_fold(crash, df, seqs, sp, seed=0, fold=0, out_dir=d2)
    with pytest.raises(ConfigMismatch):
        run_fold(changed, df, seqs, sp, seed=0, fold=0, out_dir=d2)
    # speed-only settings do not change the fingerprint
    fast = copy.deepcopy(cfg2); fast["train"]["num_workers"] = 3; fast["train"]["eval_batch_windows"] = 99
    assert run_fingerprint(fast, 0, 0) == run_fingerprint(cfg2, 0, 0)


def test_zero_shot_partial_resume_matches_uninterrupted_and_checks_fingerprint(synth, tmp_path):
    df, seqs, _ = synth
    sub = df[df["protein"].isin(sorted(seqs)[1:4])].reset_index(drop=True)
    full = zero_shot_llr(TINY, sub, seqs, "cpu", "fp32", batch_size=3, max_len=64)
    part = tmp_path / "partial.npz"
    with pytest.raises(RuntimeError, match="simulated crash"):
        zero_shot_llr(TINY, sub, seqs, "cpu", "fp32", batch_size=3, max_len=64, partial_path=part, fingerprint="A",
                      _debug_stop_after_batches=2)
    assert part.exists()
    with pytest.raises(ConfigMismatch):
        zero_shot_llr(TINY, sub, seqs, "cpu", "fp32", batch_size=3, max_len=64, partial_path=part, fingerprint="B")
    resumed = zero_shot_llr(TINY, sub, seqs, "cpu", "fp32", batch_size=3, max_len=64, partial_path=part, fingerprint="A")
    assert not part.exists()  # cleaned up after completion
    assert list(resumed["vid"]) == list(full["vid"]) and np.allclose(resumed["llr"], full["llr"], atol=1e-5)


def test_training_improves_over_loss_at_init(synth, tmp_path):
    """Training signal sanity: with a strong per-protein signal removed, rank training still lowers the
    train loss within a few epochs on the tiny model (guards against a broken optimiser/graph)."""
    df, seqs, sp = synth
    cfg = copy.deepcopy(CFG); cfg["train"]["epochs"] = 4
    run_fold(cfg, df, seqs, sp, seed=1, fold=1, out_dir=tmp_path / "t")
    losses = [r["train_loss"] for r in read_jsonl(tmp_path / "t" / "log.jsonl") if r.get("event") == "epoch"]
    assert losses[-1] < losses[0]


def test_zero_shot_llr_matches_manual_masked_marginal(synth):
    from transformers import AutoTokenizer, EsmForMaskedLM

    df, seqs, _ = synth
    sub = df[df["protein"].isin(sorted(seqs)[:3])].reset_index(drop=True)
    out = zero_shot_llr(TINY, sub, seqs, "cpu", "fp32", batch_size=4, max_len=64)
    assert len(out) == len(sub) and np.isfinite(out["llr"]).all() and list(out["vid"]) == list(sub["vid"])
    # independent recomputation of one variant straight from the HF model
    short = sub[sub["protein"].map(lambda p: len(seqs[p]) <= 64)]
    assert len(short) > 0, "need a short protein for the independent recomputation"
    r = short.iloc[0]
    tok = AutoTokenizer.from_pretrained(TINY); m = EsmForMaskedLM.from_pretrained(TINY).eval()
    seq = seqs[r["protein"]]
    ids = tok(seq, return_tensors="pt")["input_ids"]
    ids[0, r["pos"]] = tok.mask_token_id
    with torch.no_grad():
        lp = torch.log_softmax(m(input_ids=ids).logits[0, r["pos"]], -1)
    want = lp[tok.convert_tokens_to_ids(r["mt"])] - lp[tok.convert_tokens_to_ids(r["wt"])]
    assert out.set_index("vid").loc[r["vid"], "llr"] == pytest.approx(float(want), abs=1e-4)


def test_baselines_run_and_are_leak_free_in_shape(synth):
    df, seqs, sp = synth
    s = get_split(sp, 0, 0, 0.0)
    tr = df["protein"].isin(set(s["train"])).to_numpy(); te = df["protein"].isin(set(s["test"])).to_numpy()
    feats = build_features(df, seqs)
    assert len(feats) == len(df) and not feats.isna().any().any()
    assert not any(c in feats.columns for c in ("protein", "length", "label"))  # no protein-level / label columns
    grid = [dict(learning_rate=0.1, max_leaf_nodes=4, l2_regularization=0.0, max_iter=20)]
    p = fit_predict_gbm(feats[tr], df["label"].to_numpy()[tr], df["protein"].to_numpy()[tr], feats[te], sp["clusters"], 0, grid)
    assert p.shape == (te.sum(),) and ((0 <= p) & (p <= 1)).all()
    rng = np.random.default_rng(0)
    emb = {p_: rng.standard_normal(16) for p_ in seqs}
    q = fit_predict_wt_only(emb, df["protein"].to_numpy()[tr], df["label"].to_numpy()[tr], df["protein"].to_numpy()[te],
                            sp["clusters"], 0, n_pca=4, Cs=(0.1, 1.0))
    assert q.shape == (te.sum(),) and ((0 <= q) & (q <= 1)).all()


def _write_method(root, name, df, sp, signal, seed_list=(0, 1)):
    rng = np.random.default_rng(len(name))
    for seed in seed_list:
        for fold in range(3):
            te = df[df["protein"].isin(set(get_split(sp, seed, fold, 0.0)["test"]))]
            d = pd.DataFrame({"vid": te["vid"], "protein": te["protein"], "label": te["label"],
                              "score": signal * te["label"] + rng.standard_normal(len(te)), "seed": seed, "fold": fold})
            (root / name / f"seed{seed}" / f"fold{fold}").mkdir(parents=True, exist_ok=True)
            d.to_csv(root / name / f"seed{seed}" / f"fold{fold}" / "preds.csv", index=False)


def test_evaluation_pipeline_and_figures_on_synthetic_runs(synth, tmp_path):
    df, seqs, sp = synth
    runs = tmp_path / "runs"
    _write_method(runs, "lora_rank", df, sp, 1.5)
    _write_method(runs, "lora_bce", df, sp, 1.0)
    cl = sp["clusters"]
    a = load_method(runs, "lora_rank", len(df)); b = load_method(runs, "lora_bce", len(df))
    sa, pta = summarize_method(a, cl, n_boot=40, min_per_class=2)
    sb, ptb = summarize_method(b, cl, n_boot=40, min_per_class=2)
    assert sa["pooled_auroc"] > sb["pooled_auroc"] and sa["pooled_lo"] <= sa["pooled_auroc"] <= sa["pooled_hi"]
    diff = paired_diff(a, b, cl, 40, 2, pta, ptb)
    assert diff["pooled_diff"] > 0
    acm = acmg_transfer(a, cl, n_boot=10, window=40)
    assert set(acm["calibration"]) <= {"cross_fold", "in_sample"}
    # incomplete runs must be rejected rather than silently averaged
    victim = next((runs / "lora_bce" / "seed1" / "fold2").glob("preds.csv"))
    victim.unlink()
    with pytest.raises(ValueError, match="incomplete"):
        load_method(runs, "lora_bce", len(df))
    # figures from CSVs
    res = tmp_path / "results"; res.mkdir()
    pd.DataFrame([dict(method="lora_rank", **sa), dict(method="lora_bce", **sb)]).to_csv(res / "main_table.csv", index=False)
    pd.DataFrame([dict(a="lora_rank", b="lora_bce", seeds="all", **diff)]).to_csv(res / "paired_diffs.csv", index=False)
    acm.assign(method="lora_rank").to_csv(res / "acmg_transfer.csv", index=False)
    import importlib.util
    spec = importlib.util.spec_from_file_location("mf", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "scripts" / "make_figures.py"))
    mf = importlib.util.module_from_spec(spec); spec.loader.exec_module(mf)
    mf.main(res, tmp_path / "assets")
    assert (tmp_path / "assets" / "fig1_pooled_vs_within.png").stat().st_size > 5000
