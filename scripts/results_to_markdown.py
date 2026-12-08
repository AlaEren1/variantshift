"""Render results/*.csv as Markdown tables for the README (numbers are never typed by hand).
Usage: python scripts/results_to_markdown.py [results_dir] > results/tables.md"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "null_prior": "B0 constant prior (null)", "wt_only": "B1 WT-only embedding (no mutation)", "gbm_feats_only": "GBM, no PLM feature",
    "zeroshot_esm2_150M": "B2 zero-shot ESM-2 150M (masked LLR)", "gbm_llr_feats": "B3 GBM on LLR + classical features",
    "lora_bce": "B5 LoRA-ESM-2-150M, BCE", "lora_rank": "**M** LoRA-ESM-2-150M, within-protein rank loss",
    "abl_genebce": "ablation: LoRA + gene-balanced BCE (seed 0)", "abl_nollr": "ablation: LoRA + rank, no LLR input (seed 0)",
}


def ci(p, lo, hi, d=3):
    return f"{p:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def main(res: Path) -> None:
    t = pd.read_csv(res / "main_table.csv")
    t["order"] = t["method"].map({m: i for i, m in enumerate(LABELS)}).fillna(99)
    print("### Main comparison (held-out homology clusters; 95% cluster-bootstrap CI)\n")
    print("| Method | Pooled AUROC (fold-wise) | Within-gene AUROC | genes | seeds | pooled AUPRC |\n|---|---|---|---|---|---|")
    for _, r in t.sort_values("order").iterrows():
        print(f"| {LABELS.get(r['method'], r['method'])} | {ci(r['pooled_auroc'], r['pooled_lo'], r['pooled_hi'])} | "
              f"{ci(r['within_auroc'], r['within_lo'], r['within_hi'])} | {int(r['n_genes'])} | {int(r['n_seeds'])} | {r['pooled_auprc']:.3f} |")
    f = res / "paired_diffs.csv"
    if f.exists():
        d = pd.read_csv(f)
        print("\n### Paired differences A - B (paired cluster bootstrap)\n")
        print("| A | B | seeds | Δ pooled AUROC | Δ within-gene AUROC | genes |\n|---|---|---|---|---|---|")
        for _, r in d.iterrows():
            print(f"| {LABELS.get(r['a'], r['a'])} | {LABELS.get(r['b'], r['b'])} | {r['seeds']} | "
                  f"{ci(r['pooled_diff'], r['pooled_diff_lo'], r['pooled_diff_hi'])} | "
                  f"{ci(r['within_diff'], r['within_diff_lo'], r['within_diff_hi'])} | {int(r['within_n_genes'])} |")
    f = res / "acmg_transfer.csv"
    if f.exists():
        a = pd.read_csv(f)
        print("\n### ACMG PP3/BP4 evidence on held-out clusters (nominal LR+ from Pejaver et al. 2022 Table 1)\n")
        print("| Method | Calibration | Level | n | nominal LR+ | observed LR+ [95% CI] | meets nominal |\n|---|---|---|---|---|---|---|")
        for _, r in a.iterrows():
            if r["level"] == "none_reached":
                print(f"| {LABELS.get(r['method'], r['method'])} | {r['calibration']} | *no evidence level reached* | 0 | - | - | - |")
            else:
                print(f"| {LABELS.get(r['method'], r['method'])} | {r['calibration']} | {r['level']} | {int(r['n'])} | {r['nominal_lr']:.3g} | "
                      f"{ci(r['observed_lr'], r['lo'], r['hi'], 2)} | {'yes' if r['meets_nominal'] else 'NO'} |")
    f = res / "stage_times.tsv"
    if f.exists():
        s = pd.read_csv(f, sep="\t", header=None, names=["stage", "t0", "t1", "seconds"])
        print("\n### Wall-clock per stage\n")
        print("| Stage | minutes |\n|---|---|")
        for _, r in s.iterrows():
            print(f"| {r['stage']} | {r['seconds'] / 60:.1f} |")
        print(f"| **total** | **{s['seconds'].sum() / 60:.1f}** |")
    f = res / "provenance.json"
    if f.exists():
        p = json.loads(f.read_text())
        print(f"\n*Provenance:* cluster method `{p['cluster_method']}`, {p['n_clusters']} clusters, {p['n_variants']:,} variants, "
              f"torch {p['torch']}, transformers {p['transformers']}, {p['n_boot']} bootstrap draws.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to a legacy codepage
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results")
