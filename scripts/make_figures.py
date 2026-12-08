"""Figures from results/*.csv only (no hard-coded numbers). Writes PNGs to assets/."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "null_prior": "B0 gene-prior null", "wt_only": "B1 WT-only embedding", "gbm_feats_only": "GBM (no PLM)",
    "zeroshot_esm2_8M": "zero-shot 8M (smoke)", "zeroshot_esm2_35M": "zero-shot 35M", "zeroshot_esm2_150M": "zero-shot 150M", "zeroshot_esm2_650M": "zero-shot 650M",
    "gbm_llr_feats": "B3 GBM+LLR", "frozen_head": "B4 frozen+head", "lora_bce": "B5 LoRA BCE",
    "lora_rank": "M LoRA rank", "abl_genebce": "abl: gene-bal. BCE", "abl_bcerank": "abl: BCE+rank", "abl_nollr": "abl: no LLR",
}
OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]


def main(results: Path, assets: Path) -> None:
    assets.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(results / "main_table.csv")
    t["label"] = t["method"].map(LABELS).fillna(t["method"])
    t = t.sort_values("within_auroc")

    # 1. pooled vs within-gene AUROC with cluster-bootstrap CIs
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 1.6))
    y = np.arange(len(t))
    ax.errorbar(t["pooled_auroc"], y + 0.17, xerr=[t["pooled_auroc"] - t["pooled_lo"], t["pooled_hi"] - t["pooled_auroc"]],
                fmt="o", color=OKABE[0], label="pooled AUROC", capsize=2)
    ax.errorbar(t["within_auroc"], y - 0.17, xerr=[t["within_auroc"] - t["within_lo"], t["within_hi"] - t["within_auroc"]],
                fmt="s", color=OKABE[1], label="within-gene AUROC (mean over genes)", capsize=2)
    ax.axvline(0.5, color="grey", ls=":", lw=1)
    ax.set_yticks(y, t["label"]); ax.set_xlabel("AUROC on held-out homology clusters (95% cluster-bootstrap CI)")
    ax.legend(loc="upper left", frameon=False); ax.set_title("Pooled vs within-gene discrimination")
    fig.tight_layout(); fig.savefig(assets / "fig1_pooled_vs_within.png", dpi=200); plt.close(fig)

    # 2. paired differences
    f = results / "paired_diffs.csv"
    if f.exists():
        d = pd.read_csv(f)
        if len(d):
            d["name"] = d["a"].map(LABELS).fillna(d["a"]) + "  −  " + d["b"].map(LABELS).fillna(d["b"])
            fig, ax = plt.subplots(figsize=(8, 0.5 * len(d) + 1.6))
            y = np.arange(len(d))
            ax.errorbar(d["pooled_diff"], y + 0.17, xerr=[d["pooled_diff"] - d["pooled_diff_lo"], d["pooled_diff_hi"] - d["pooled_diff"]], fmt="o", color=OKABE[0], label="Δ pooled", capsize=2)
            ax.errorbar(d["within_diff"], y - 0.17, xerr=[d["within_diff"] - d["within_diff_lo"], d["within_diff_hi"] - d["within_diff"]], fmt="s", color=OKABE[1], label="Δ within-gene", capsize=2)
            ax.axvline(0, color="grey", lw=1); ax.set_yticks(y, d["name"]); ax.legend(frameon=False)
            ax.set_xlabel("AUROC difference (paired cluster bootstrap, 95% CI)")
            fig.tight_layout(); fig.savefig(assets / "fig2_paired_differences.png", dpi=200); plt.close(fig)

    # 3. ACMG: observed vs nominal LR+ per level
    f = results / "acmg_transfer.csv"
    if f.exists():
        a = pd.read_csv(f)
        a = a[a["calibration"].isin(["own_model_val", "cross_fold"]) & a["nominal_lr"].notna()]  # primary calibrations; skip "none_reached" rows
        if len(a):
            methods = list(a["method"].unique())
            fig, axes = plt.subplots(1, len(methods), figsize=(3.6 * len(methods), 3.6), squeeze=False)
            for ax, m in zip(axes[0], methods):
                s = a[a["method"] == m].copy()
                ax.errorbar(s["nominal_lr"], s["observed_lr"], yerr=[(s["observed_lr"] - s["lo"]).clip(lower=0), (s["hi"] - s["observed_lr"]).clip(lower=0)], fmt="o", color=OKABE[0])
                lim = [min(s["nominal_lr"].min(), s["observed_lr"].min()) * 0.5, max(s["nominal_lr"].max(), s["hi"].max()) * 2]
                ax.plot(lim, lim, color="grey", ls="--", lw=1); ax.set_xscale("log"); ax.set_yscale("log")
                ax.set_title(LABELS.get(m, m)); ax.set_xlabel("nominal LR+ (Pejaver Table 1)"); ax.set_ylabel("observed LR+, unseen clusters")
            fig.text(0.5, 0.005, "PP3 levels (nominal LR+ > 1) should sit on or above the dashed line; BP4 levels (nominal LR+ < 1) on or below it. Both mean the evidence was not over-claimed.", ha="center", fontsize=8, color="#444")
            fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(assets / "fig3_acmg_transfer.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default=str(ROOT / "results"))
    ap.add_argument("--assets_dir", default=str(ROOT / "assets"))
    a = ap.parse_args()
    main(Path(a.results_dir), Path(a.assets_dir))
