"""Aggregate all runs in --output_dir into results/*.csv (the only source of numbers for the README)."""
import json
import platform
from pathlib import Path

import pandas as pd

from _common import ROOT, base_parser, get_cfg, load_data, splits_path
from variantshift.evaluation import acmg_own_model, acmg_transfer, load_method, paired_diff, summarize_method
from variantshift.splits import load_splits

ZS_REF = ["zeroshot_esm2_650M", "zeroshot_esm2_150M", "zeroshot_esm2_8M"]  # first available = reference
PAIRS = [  # (A, B, which seeds of A/B to use): reported as A - B
    ("lora_rank", "lora_bce", None),
    ("lora_rank", "ZS", None),
    ("lora_bce", "ZS", None),
    ("gbm_llr_feats", "ZS", None),
    ("lora_rank", "frozen_head", None),
    ("lora_rank", "gbm_llr_feats", None),
    ("abl_genebce", "lora_bce", "0"),
    ("abl_bcerank", "lora_rank", "0"),
    ("abl_nollr", "lora_rank", "0"),
]


def main():
    p = base_parser(__doc__)
    p.add_argument("--results_dir", default=str(ROOT / "results"))
    args = p.parse_args()
    cfg = get_cfg(args)
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    variants, _ = load_data(cfg)
    n_expected = len(variants)
    cluster_of = load_splits(splits_path(cfg, args.output_dir))["clusters"]
    n_boot, mpc = cfg["eval"]["n_boot"], cfg["eval"]["min_per_class"]

    run_dir = Path(args.output_dir)
    methods = sorted(d.name for d in run_dir.iterdir() if d.is_dir() and any(d.rglob("preds.csv")))
    preds, rows, pts = {}, [], {}
    for m in methods:
        preds[m] = load_method(run_dir, m, n_expected)
        summ, pt = summarize_method(preds[m], cluster_of, n_boot, mpc)
        pts[m] = pt
        rows.append(dict(method=m, **summ))
        print(f"{m}: pooled {summ['pooled_auroc']:.4f}  within {summ['within_auroc']:.4f} (n_genes={summ['n_genes']})", flush=True)
    pd.DataFrame(rows).to_csv(out / "main_table.csv", index=False)

    zs = next((z for z in ZS_REF if z in preds), None)
    diffs = []
    for a, b, seed in PAIRS:
        b = zs if b == "ZS" else b
        if a not in preds or b is None or b not in preds:
            continue
        pa = {seed: preds[a][seed]} if seed and seed in preds[a] else preds[a]
        pb = {seed: preds[b][seed]} if seed and seed in preds[b] else preds[b]
        diffs.append(dict(a=a, b=b, seeds=seed or "all", **paired_diff(pa, pb, cluster_of, n_boot, mpc, pts[a], pts[b])))
    pd.DataFrame(diffs).to_csv(out / "paired_diffs.csv", index=False)

    acmg_rows = []
    a_cfg = cfg["eval"]["acmg"]
    for m in [x for x in ("lora_bce", "lora_rank", "frozen_head") if x in preds]:  # PRIMARY: own-model val calibration
        seed = sorted(k for k in preds[m] if k != "all")[0]
        if all((fd / "val_preds.csv").exists() for fd in (run_dir / m / f"seed{seed}").glob("fold*")):
            acmg_rows.append(acmg_own_model(run_dir, m, seed, cluster_of, a_cfg["n_boot"], a_cfg["window"]).assign(method=m))
    if zs:  # fold-independent scale: cross-cluster calibration is legitimate (one model, one scale)
        acmg_rows.append(acmg_transfer(preds[zs], cluster_of, a_cfg["n_boot"], a_cfg["window"], scale_tag="").assign(method=zs))
    for m in [x for x in ("gbm_llr_feats", "wt_only") if x in preds]:  # SECONDARY: pooled fold-model scales (biased)
        acmg_rows.append(acmg_transfer(preds[m], cluster_of, a_cfg["n_boot"], a_cfg["window"], scale_tag="_pooled_scales").assign(method=m))
    if acmg_rows:
        pd.concat(acmg_rows).to_csv(out / "acmg_transfer.csv", index=False)

    costs = []
    for m in methods:
        for f in sorted((run_dir / m).rglob("DONE.json")) + sorted((run_dir / m).rglob("COST*.json")):
            costs.append(dict(method=m, file=str(f.relative_to(run_dir)), **json.loads(f.read_text())))
    if costs:
        pd.DataFrame(costs).to_csv(out / "run_costs.csv", index=False)
    import torch, transformers, sklearn
    (out / "provenance.json").write_text(json.dumps(dict(
        python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
        sklearn=sklearn.__version__, n_variants=n_expected, n_clusters=len(set(cluster_of.values())),
        cluster_method=cfg["cluster"]["method"], n_boot=n_boot, methods=methods, zero_shot_reference=zs), indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
