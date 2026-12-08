"""Baselines B0-B3: training-fold prior, WT-only embedding, zero-shot ESM-2 LLR, tuned GBM."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from _common import base_parser, get_cfg, get_splits, load_data
from variantshift.baselines import SMALL_GBM_GRID, build_features, fit_predict_gbm, fit_predict_wt_only, wt_embeddings, zero_shot_llr
from variantshift.splits import get_split
from variantshift.utils import check_fingerprint, config_fingerprint, get_device, pick_precision, vram_stats


def gpu_name() -> str:
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def write_cost(path: Path, seconds: float, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(wall_seconds=seconds, gpu=gpu_name(), **vram_stats(), **extra), default=float))


def save_preds(out: Path, df: pd.DataFrame) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "preds.csv", index=False)


if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--skip_zero_shot", action="store_true")
    args = p.parse_args()
    cfg = get_cfg(args)
    out_root = Path(args.output_dir)
    variants, seqs = load_data(cfg)
    splits = get_splits(cfg, variants, seqs, args.output_dir)
    cluster_of = splits["clusters"]
    device = get_device()
    precision = pick_precision(device)
    llrs: dict[str, pd.DataFrame] = {}
    GRID = SMALL_GBM_GRID if cfg["baselines"].get("gbm_small") else None

    # ---- B2: zero-shot masked-marginal LLR (fold-independent, so one pass over all variants)
    if not args.skip_zero_shot:
        for name in cfg["baselines"]["zero_shot_use"]:
            bb = cfg["baselines"]["zero_shot_models"][name]
            f = out_root / f"zeroshot_{name}" / "all" / "preds.csv"
            ctx = min(cfg["data"]["max_tokens"], cfg["baselines"]["zero_shot_context"])
            fp = config_fingerprint({"backbone": bb, "context": ctx, "n_variants": len(variants),
                                     "cluster": cfg["cluster"]["method"]})
            meta = f.parent / "COST.json"
            if f.exists():
                check_fingerprint(json.loads(meta.read_text()).get("config_fingerprint") if meta.exists() else None, fp, str(f))
                llrs[name] = pd.read_csv(f)[["vid", "llr"]]
                continue
            print(f"== zero-shot {name} ({bb}), context {ctx}", flush=True)
            t0 = time.time()
            if device == "cuda":
                import torch; torch.cuda.reset_peak_memory_stats()
            f.parent.mkdir(parents=True, exist_ok=True)
            d = zero_shot_llr(bb, variants, seqs, device, precision, cfg["baselines"]["zero_shot_batch"], ctx, 50,
                              partial_path=f.parent / "partial.npz", fingerprint=fp)
            d["score"] = -d["llr"]  # pathogenic = more negative LLR
            d = d.merge(variants[["vid", "protein", "label"]], on="vid")
            save_preds(f.parent, d)
            write_cost(meta, time.time() - t0, backbone=bb, context=ctx, n_variants=len(variants), config_fingerprint=fp)
            llrs[name] = d[["vid", "llr"]]

    feats = build_features(variants, seqs, {f"llr_{k}": v for k, v in llrs.items()})
    y = variants["label"].to_numpy()
    prot = variants["protein"].to_numpy()
    emb = None
    for seed in cfg["seeds"]:
        for fold in range(cfg["n_folds"]):
            sp = get_split(splits, seed, fold, 0.0)
            te_mask = variants["protein"].isin(set(sp["test"])).to_numpy()
            tr_mask = variants["protein"].isin(set(sp["train"] + sp["val"])).to_numpy()
            te = variants[te_mask]

            def meta(score):
                return pd.DataFrame({"vid": te["vid"].values, "protein": te["protein"].values,
                                     "label": te["label"].values, "score": score, "seed": seed, "fold": fold})

            d0 = out_root / "null_prior" / f"seed{seed}" / f"fold{fold}"  # B0: constant => AUROC 0.5
            if not (d0 / "preds.csv").exists():
                save_preds(d0, meta(np.full(te_mask.sum(), y[tr_mask].mean())))
            d1 = out_root / "wt_only" / f"seed{seed}" / f"fold{fold}"  # B1: gene-shortcut test
            if not (d1 / "preds.csv").exists():
                if emb is None:
                    print("== WT embeddings", flush=True)
                    t_emb = time.time()
                    emb = wt_embeddings(cfg["baselines"]["wt_embedding_backbone"], seqs, device, precision,
                                        cfg["data"]["max_tokens"])
                    write_cost(out_root / "wt_only" / "COST_embeddings.json", time.time() - t_emb,
                               backbone=cfg["baselines"]["wt_embedding_backbone"])
                save_preds(d1, meta(fit_predict_wt_only(emb, prot[tr_mask], y[tr_mask], prot[te_mask], cluster_of, seed)))
            d3 = out_root / "gbm_llr_feats" / f"seed{seed}" / f"fold{fold}"  # B3: LLR + classical features
            if llrs and not (d3 / "preds.csv").exists():
                t3 = time.time()
                save_preds(d3, meta(fit_predict_gbm(feats[tr_mask], y[tr_mask], prot[tr_mask], feats[te_mask], cluster_of, seed, GRID)))
                write_cost(d3 / "COST.json", time.time() - t3)
            d3b = out_root / "gbm_feats_only" / f"seed{seed}" / f"fold{fold}"  # B3 without any PLM feature
            if not (d3b / "preds.csv").exists():
                cols = [c for c in feats.columns if not c.startswith("llr_")]
                save_preds(d3b, meta(fit_predict_gbm(feats.loc[tr_mask, cols], y[tr_mask], prot[tr_mask],
                                                     feats.loc[te_mask, cols], cluster_of, seed, GRID)))
            print(f"baselines seed={seed} fold={fold} done", flush=True)
