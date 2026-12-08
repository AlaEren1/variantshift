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
