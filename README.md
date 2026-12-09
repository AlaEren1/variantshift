# variantshift — do fine-tuned protein language models learn *variants* or *genes*?

A leave-**homology-cluster**-out audit of LoRA-tuned ESM-2 on ClinVar-derived missense variants, with within-gene metrics,
a gene-shortcut test, and ACMG PP3/BP4 evidence-strength transfer to unseen proteins.
Everything here was run end-to-end: code, tests, and a ~4-hour GPU run whose numbers are the ones in the tables below.

## TL;DR (what the experiment found)

| Question (pre-registered in [`RESEARCH_PROPOSAL.md`](RESEARCH_PROPOSAL.md)) | Verdict | Evidence |
|---|---|---|
| **H1** A model that sees only the *unmutated* protein beats chance on unseen homology clusters (gene-level shortcut exists) | **Supported** | WT-only embedding: pooled AUROC **0.674** [0.650, 0.697] |
| **H2** LoRA fine-tuning improves pooled AUROC more than within-gene AUROC (it partly learns gene priors) | **Directionally supported**; difference of gains not formally tested | vs zero-shot: pooled **+0.094** [0.079, 0.108], within-gene **+0.071** [0.064, 0.078]. The within-gene gain is large, so fine-tuning learns real variant-level signal too |
| **H3** A within-protein ranking loss improves within-gene AUROC over BCE | **Falsified** | Δ within-gene **+0.001** [−0.001, 0.002] (zero); pooled −0.009 [−0.012, −0.005] |
| **H4** PP3/BP4 evidence thresholds over-claim on unseen genes | **Falsified on this benchmark** (with caveats below) | every level reached by the LoRA models meets its nominal LR⁺ on held-out clusters |

The proposed method (rank loss) did **not** beat plain BCE fine-tuning. That is a real, reported negative result, not tuned away.

![pooled vs within-gene AUROC](assets/fig1_pooled_vs_within.png)

## The problem

Missense variants (single amino-acid changes) are classed pathogenic or benign using tools whose continuous scores are mapped to
ACMG/AMP evidence strength (PP3 / BP4). Two things make ClinVar-based numbers hard to trust:

1. **Gene identity leaks.** Genes differ enormously in their pathogenic fraction, so a model that merely recognises *which protein*
   it is looking at scores well. A 2026 preprint (bioRxiv 2026.08.21.746180; I read only the abstract) argues this dominates ClinVar
   benchmarks. A gene-lookup null scores exactly 0.5 under leave-gene-out, but that only rules out a lookup table, not a model that sees the
   unmutated protein and learns "this *kind* of protein tends to carry pathogenic variants" (hypothesis H1).
2. **Evidence strength is calibrated on genes a tool has seen**, while clinics apply it to new ones (H4).

## Method

* **Data:** ProteinGym v1.3 clinical substitutions (ClinVar-derived): 62,727 missense variants, 2,525 proteins, 32,000 pathogenic / 30,727 benign.
* **Split (the leakage barrier):** proteins → **MMseqs2 clusters at 30% identity** (1,840 clusters; largest = 3.1% of variants) → grouped CV over
  *clusters* × 3 seeds. The split code asserts zero protein/cluster overlap between train, validation and test for every seed and fold at run time, and the test-suite checks it. (A first k-mer clustering merged only 47 of 2,525
  proteins, i.e. it only removed near-duplicates; I replaced it with MMseqs2 as the primary method after measuring that.)
* **Models:** B0 constant prior · B1 WT-only embedding (no mutation information) · B2 zero-shot ESM-2 150M masked-marginal LLR · B3 tuned GBM on LLR +
  BLOSUM62/physico-chemical features (and a no-PLM version) · B5 LoRA-ESM-2-150M with BCE · **M** the same with a within-protein ranking loss
  (invariant to per-gene score offsets) · two ablations. One backbone pass per protein window scores every variant in it; the head starts exactly at the
  zero-shot ranking.
* **Metrics:** pooled AUROC computed **within each held-out fold and averaged** (concatenating out-of-fold predictions adds a between-fold signal — a
  constant predictor scored 0.376 that way before I fixed it); **within-gene AUROC** (mean over the 1,189 proteins with ≥3 variants of each class);
  every CI is a **cluster bootstrap** (variants of one protein are correlated); paired differences use the same resample for both models.
* **ACMG transfer:** thresholds are fitted per fold on that *same model's* validation-cluster predictions (its own score scale) and applied to its
  held-out clusters, following the PP3/BP4 likelihood-ratio levels of Pejaver et al. 2022 (AJHG 109:2163). This is a **simplified re-implementation,
  not a reproduction** (no gnomAD reference set; constants read from the paper text, supplement not read).

## The lean configuration that was actually run

Compute was limited (Colab Pro, ~195 units, T4-class GPU), so the executed version is [`configs/lean.yaml`](configs/lean.yaml): **3-fold** grouped CV × 3 seeds,
**1 epoch** of LoRA fine-tuning, zero-shot baseline with **ESM-2 150M only** (no 650M), two ablations on one seed, no frozen-backbone baseline. Hypotheses and
the split are unchanged. The deviations from the full plan and their consequences are tabulated in `RESEARCH_PROPOSAL.md` §12.

## Results

All numbers below are generated from [`results/`](results/) by `scripts/results_to_markdown.py` (nothing typed by hand).

### Main comparison (held-out homology clusters; 95% cluster-bootstrap CI)

| Method | Pooled AUROC (fold-wise) | Within-gene AUROC | genes | seeds | pooled AUPRC |
|---|---|---|---|---|---|
| B0 constant prior (null) | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 1189 | 3 | 0.502 |
| B1 WT-only embedding (no mutation) | 0.674 [0.650, 0.697] | 0.500 [0.500, 0.500] | 1189 | 3 | 0.647 |
| GBM, no PLM feature | 0.743 [0.730, 0.756] | 0.743 [0.733, 0.753] | 1189 | 3 | 0.740 |
| B2 zero-shot ESM-2 150M (masked LLR) | 0.828 [0.809, 0.847] | 0.835 [0.825, 0.845] | 1189 | 1 | 0.866 |
| B3 GBM on LLR + classical features | 0.865 [0.853, 0.878] | 0.871 [0.863, 0.879] | 1189 | 3 | 0.887 |
| B5 LoRA-ESM-2-150M, BCE | 0.922 [0.913, 0.929] | 0.906 [0.899, 0.913] | 1189 | 3 | 0.927 |
| **M** LoRA-ESM-2-150M, within-protein rank loss | 0.913 [0.903, 0.921] | 0.907 [0.900, 0.913] | 1189 | 3 | 0.917 |
| ablation: LoRA + gene-balanced BCE (seed 0) | 0.921 [0.912, 0.928] | 0.905 [0.898, 0.912] | 1189 | 1 | 0.927 |
| ablation: LoRA + rank, no LLR input (seed 0) | 0.904 [0.894, 0.914] | 0.894 [0.888, 0.901] | 1189 | 1 | 0.908 |

### Paired differences A - B (paired cluster bootstrap)

| A | B | seeds | Δ pooled AUROC | Δ within-gene AUROC | genes |
|---|---|---|---|---|---|
| **M** LoRA-ESM-2-150M, within-protein rank loss | B5 LoRA-ESM-2-150M, BCE | all | -0.009 [-0.012, -0.005] | 0.001 [-0.001, 0.002] | 1189 |
| **M** LoRA-ESM-2-150M, within-protein rank loss | B2 zero-shot ESM-2 150M (masked LLR) | all | 0.085 [0.072, 0.098] | 0.072 [0.065, 0.078] | 1189 |
| B5 LoRA-ESM-2-150M, BCE | B2 zero-shot ESM-2 150M (masked LLR) | all | 0.094 [0.079, 0.108] | 0.071 [0.064, 0.078] | 1189 |
| B3 GBM on LLR + classical features | B2 zero-shot ESM-2 150M (masked LLR) | all | 0.037 [0.029, 0.045] | 0.036 [0.031, 0.042] | 1189 |
| **M** LoRA-ESM-2-150M, within-protein rank loss | B3 GBM on LLR + classical features | all | 0.048 [0.041, 0.055] | 0.036 [0.031, 0.041] | 1189 |
| ablation: LoRA + gene-balanced BCE (seed 0) | B5 LoRA-ESM-2-150M, BCE | 0 | -0.002 [-0.003, -0.001] | -0.001 [-0.002, 0.001] | 1189 |
| ablation: LoRA + rank, no LLR input (seed 0) | **M** LoRA-ESM-2-150M, within-protein rank loss | 0 | -0.009 [-0.012, -0.007] | -0.012 [-0.015, -0.009] | 1189 |

### ACMG PP3/BP4 evidence on held-out clusters (nominal LR+ from Pejaver et al. 2022 Table 1)

| Method | Calibration | Level | n | nominal LR+ | observed LR+ [95% CI] | meets nominal |
|---|---|---|---|---|---|---|
| B5 LoRA-ESM-2-150M, BCE | own_model_val | BP4_moderate | 13864 | 0.173 | 0.05 [0.04, 0.06] | yes |
| B5 LoRA-ESM-2-150M, BCE | own_model_val | BP4_supporting | 10264 | 0.416 | 0.21 [0.18, 0.24] | yes |
| B5 LoRA-ESM-2-150M, BCE | own_model_val | PP3_moderate | 14209 | 5.79 | 23.69 [18.90, 28.07] | yes |
| B5 LoRA-ESM-2-150M, BCE | own_model_val | PP3_strong | 3357 | 33.5 | 87.38 [60.96, 137.64] | yes |
| B5 LoRA-ESM-2-150M, BCE | own_model_val | PP3_supporting | 4809 | 2.41 | 5.75 [5.07, 6.50] | yes |
| **M** LoRA-ESM-2-150M, within-protein rank loss | own_model_val | BP4_moderate | 11459 | 0.173 | 0.05 [0.04, 0.06] | yes |
| **M** LoRA-ESM-2-150M, within-protein rank loss | own_model_val | BP4_supporting | 11143 | 0.416 | 0.18 [0.16, 0.21] | yes |
| **M** LoRA-ESM-2-150M, within-protein rank loss | own_model_val | PP3_moderate | 13464 | 5.79 | 19.51 [15.82, 22.53] | yes |
| **M** LoRA-ESM-2-150M, within-protein rank loss | own_model_val | PP3_strong | 4288 | 33.5 | 67.11 [47.26, 94.20] | yes |
| **M** LoRA-ESM-2-150M, within-protein rank loss | own_model_val | PP3_supporting | 4776 | 2.41 | 4.56 [3.93, 5.13] | yes |
| B2 zero-shot ESM-2 150M (masked LLR) | cross_fold | BP4_supporting | 447 | 0.416 | 0.33 [0.25, 0.43] | yes |
| B2 zero-shot ESM-2 150M (masked LLR) | cross_fold | PP3_moderate | 10314 | 5.79 | 20.74 [17.48, 23.52] | yes |
| B2 zero-shot ESM-2 150M (masked LLR) | cross_fold | PP3_strong | 2813 | 33.5 | 93.85 [51.04, 164.31] | yes |
| B2 zero-shot ESM-2 150M (masked LLR) | cross_fold | PP3_supporting | 4663 | 2.41 | 6.11 [5.08, 7.31] | yes |
| B2 zero-shot ESM-2 150M (masked LLR) | in_sample | BP4_supporting | 314 | 0.416 | 0.30 [0.22, 0.39] | yes |
| B2 zero-shot ESM-2 150M (masked LLR) | in_sample | PP3_moderate | 7489 | 5.79 | 28.22 [22.94, 32.05] | yes |
| B2 zero-shot ESM-2 150M (masked LLR) | in_sample | PP3_strong | 3123 | 33.5 | 112.24 [63.64, 182.05] | yes |
| B2 zero-shot ESM-2 150M (masked LLR) | in_sample | PP3_supporting | 7177 | 2.41 | 7.20 [6.06, 8.42] | yes |
| B3 GBM on LLR + classical features | cross_fold_pooled_scales | BP4_moderate | 2771 | 0.173 | 0.08 [0.07, 0.10] | yes |
| B3 GBM on LLR + classical features | cross_fold_pooled_scales | BP4_supporting | 13984 | 0.416 | 0.20 [0.17, 0.23] | yes |
| B3 GBM on LLR + classical features | cross_fold_pooled_scales | PP3_moderate | 13221 | 5.79 | 21.81 [18.23, 25.81] | yes |
| B3 GBM on LLR + classical features | cross_fold_pooled_scales | PP3_strong | 1523 | 33.5 | 82.66 [31.08, 199.07] | yes |
| B3 GBM on LLR + classical features | cross_fold_pooled_scales | PP3_supporting | 5013 | 2.41 | 4.75 [3.95, 5.37] | yes |
| B3 GBM on LLR + classical features | in_sample_pooled_scales | BP4_moderate | 3123 | 0.173 | 0.08 [0.07, 0.10] | yes |
| B3 GBM on LLR + classical features | in_sample_pooled_scales | BP4_supporting | 12170 | 0.416 | 0.19 [0.16, 0.22] | yes |
| B3 GBM on LLR + classical features | in_sample_pooled_scales | PP3_moderate | 14356 | 5.79 | 23.68 [19.61, 28.47] | yes |
| B3 GBM on LLR + classical features | in_sample_pooled_scales | PP3_strong | 314 | 33.5 | 120.03 [29.85, 824.41] | yes |
| B3 GBM on LLR + classical features | in_sample_pooled_scales | PP3_supporting | 4991 | 2.41 | 4.87 [4.11, 5.53] | yes |
| B1 WT-only embedding (no mutation) | cross_fold_pooled_scales | BP4_moderate | 797 | 0.173 | 0.30 [0.04, 0.43] | NO |
| B1 WT-only embedding (no mutation) | cross_fold_pooled_scales | BP4_supporting | 105 | 0.416 | 0.08 [0.06, 0.92] | yes |
| B1 WT-only embedding (no mutation) | in_sample_pooled_scales | *no evidence level reached* | 0 | - | - | - |

### Wall-clock per stage

| Stage | minutes |
|---|---|
| download | 0.6 |
| baselines | 41.5 |
| neural | 178.1 |
| evaluate | 18.2 |
| figures | 0.1 |
| **total** | **238.4** |

*Provenance:* cluster method `mmseqs`, 1840 clusters, 62,727 variants, torch 2.14.1+cu130, transformers 5.27.0, 500 bootstrap draws.

![paired differences](assets/fig2_paired_differences.png)

![ACMG evidence transfer](assets/fig3_acmg_transfer.png)

### Compute actually used

Tesla T4 (16 GB), fp16 + gradient scaling, peak VRAM 7.3 GB, ~7.3 min per LoRA fold, ~34 min for the zero-shot pass over 54,681 mask positions,
**3.97 h end-to-end ≈ 5.5 Colab compute units** (1.32 units/h). Per-run costs are in `results/run_costs.csv`.

## Reading the results honestly

* **Fine-tuning helps for real.** LoRA lifts within-gene AUROC from 0.835 (zero-shot) to 0.906 on proteins it never saw, which a pure gene-prior shortcut
  cannot produce. The larger pooled gain (+0.094 vs +0.071) is consistent with some of the improvement being protein-level information.
* **The simple ranking-loss idea did not work.** It ties BCE on the metric it targets and loses on pooled AUROC, as expected when cross-gene score
  comparability is no longer trained. Ablations (one seed) show gene-balanced BCE changes nothing and that removing the zero-shot LLR input costs −0.012 within-gene.
* **"Thresholds transfer" is conditional.** Observed LR⁺ exceeds nominal at all levels (e.g. PP3_strong 87.4 [61.0, 137.6] vs 33.5), partly because the
  thresholds use a conservative one-sided 95% bound. This is a statement about a curated, near-balanced benchmark, not about clinical practice.
* **A strong tabular baseline is hard to beat cheaply.** GBM on LLR + classical features reaches 0.865 pooled; classical features alone reach 0.743.

## Limitations (known, not hidden)

* **Benchmark ≠ clinic.** The set is ~51% pathogenic by curation, not the clinical prior; ClinVar labels are noisy and submitter-biased. High AUROC here is not
  evidence of diagnostic performance, and nothing in this repository is validated for clinical use.
* **Lean budget.** 1 epoch, 3-fold CV (each model sees ~67% of clusters), 150M backbone only. Models may be under-trained, and the strongest zero-shot
  baseline (650M) was not evaluated, so "LoRA vs zero-shot" is a 150M-vs-150M statement.
* **"Unseen" means unseen *clusters at 30% identity*.** Remote homologs may remain across folds, and ESM-2 pretraining included human proteins.
* **Uncertainty covers cluster resampling, not everything.** Seed-to-seed spread is tiny (pooled AUROC SD ≈ 0.001), the zero-shot baseline is deterministic (one
  "seed"), and the two ablations are single-seed. The difference-of-gains in H2 was not formally tested.
* **No external dataset or time-based split** was evaluated.
* **ACMG analysis is simplified** (see Method) and is not a reproduction of Pejaver et al.

## What went wrong on the way (and was fixed)

Kept because it shows how the numbers were earned: pooled AUROC was inflated/deflated by concatenating folds (fixed, regression-tested); ACMG thresholds fitted
across different fold models mixed score scales (now per-model); `is_bf16_supported()` is True on a T4 via slow emulation (now bf16 only on compute capability ≥ 8);
a Windows line-ending slip broke the shell runner on Linux (fixed, tested). Full log: [`DECISION_LOG.md`](DECISION_LOG.md).

## Reproduce

Tests (CPU, ~1 min; downloads a 31 MB tiny ESM-2 once):

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch && pip install -r requirements.txt && pip install -e .
python -m pytest -q
```

The run that produced the tables (Colab T4; install MMseqs2 first: `apt-get install -y mmseqs2`):

```bash
CLUSTER=mmseqs SENSITIVITY=0 bash scripts/run_all.sh <output_dir> t4_16gb+lean     # ~4 h
python scripts/results_to_markdown.py <output_dir>/mmseqs/results > results/tables.md
```

Full plan on a larger GPU: `bash scripts/run_all.sh <out> a100_40gb` (5-fold, 3 epochs, 650M zero-shot; not executed). Everything is resumable, and a cached
artifact whose config changed is refused. A Colab runner notebook is in `notebooks/`.

## Layout

`src/variantshift/` library · `scripts/` CLIs · `configs/` YAML (base, GPU presets, lean, experiments) · `tests/` pytest · `results/` + `assets/` the
numbers and figures above · `DECISION_LOG.md` · `RESEARCH_PROPOSAL.md` (pre-registered hypotheses, plan, lean amendment).

## References

ESM-2: Lin et al., *Science* 2023. ProteinGym: Notin et al., NeurIPS 2023. LoRA: Hu et al., 2021. MMseqs2: Steinegger & Söding, *Nat. Biotechnol.* 2017.
PP3/BP4 calibration: Pejaver et al., *Am. J. Hum. Genet.* 109:2163 (2022).

## License

MIT (see [`LICENSE`](LICENSE)). The raw ProteinGym/ClinVar tables are not included; `scripts/download_data.py` fetches them from their
original sources and they carry their own terms. The `v0.1-lean-run` release archive contains per-variant model scores together with the
protein accession and the ClinVar-derived label, i.e. derived data: check the upstream terms before reusing it.
