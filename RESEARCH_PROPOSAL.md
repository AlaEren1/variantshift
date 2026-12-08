# Research Proposal — Do fine-tuned protein language models learn *variants* or *genes*?

Status: Phase 1 locked 2026-12-08. Nothing below reports a result; every number marked
"measured" was measured by a command run in this repo, everything else is a plan or an estimate.

## 1. Landscape search (what was and was not found)

Searches were run on 2026-12-08. Hits are preprints unless noted; I have not independently verified
their numbers, and I only read abstracts/snippets, not full texts.

| Sub-area | What exists | What I did *not* find |
|---|---|---|
| Single-cell perturbation | Several benchmarks report that additive / mean / linear baselines match or beat scGPT, Geneformer etc. (PertEval-scFM, Ahlmann-Eltze et al., VCBench). A bioRxiv paper argues common metrics are poorly calibrated. | Distribution-free (conformal) intervals for unseen-perturbation effects — a single search, so weak evidence of absence. |
| ECG / biosignal | ECG foundation models, BenchECG, cross-population work. Third-party repos on conformal coverage under hospital shift. | A peer-reviewed study combining a foundation model, calibration and cross-hospital shift. |
| Molecular scaffold OOD | BOOM benchmark, several 2026 conformal / scaffold-shift papers, a community TDC-ADMET conformal repo. | (Crowded — rejected.) |
| Missense variant effect | Zero-shot ESM scoring; ESM fine-tuning papers; Pejaver et al. 2022 PP3/BP4 calibration; **a 2026 preprint arguing ClinVar benchmarks are dominated by gene identity** (bioRxiv 2026.08.21.746180, abstract read only). | LoRA-tuned ESM-2 evaluated with leave-cluster-out splits **and** within-gene metrics **and** ACMG evidence-strength transfer to unseen genes. One targeted search found none. |

## 2. Three candidates

**C1 — Gene-shift-robust missense pathogenicity with LoRA-ESM-2 and ACMG evidence transfer.**
ProteinGym clinical substitutions (ClinVar-derived; 62,727 variants, 2,525 proteins).
**C2 — Conformal coverage of ECG foundation models across hospitals.** PTB-XL / CODE-15% / others.
**C3 — Conformal intervals for unseen-perturbation transcriptional effects.** Replogle K562 / Norman.

| Criterion (1–5) | C1 | C2 | C3 |
|---|---|---|---|
| Gap significance | 4 | 3 | 4 |
| Technical depth | 4 | 3 | 4 |
| Colab Pro compute fit | 5 | 3 | 2 |
| Data availability | 5 (verified) | 3 (large, multi-source, unverified) | 3 (unverified URLs) |
| GitHub portfolio signal | 4 | 4 | 4 |
| **Total** | **22** | **16** | **17** |

Caveat on the scoring: the scores are my judgement, and only C1's data access was actually tested
(the zip downloads without login; 2,525 CSVs). C3 at gene-level pseudobulk is CPU-scale, which
violates the "substantive scale" requirement; going to single-cell resolution would change that
but I did not scope it.

**Why C1 wins.** (i) It is the only candidate whose data access I verified. (ii) The frozen-per-protein
forward-pass design makes full-scale LoRA fine-tuning with multi-seed grouped CV fit in hours.
(iii) It has a direct clinical interpretation (ACMG PP3/BP4 evidence strength), which matches the
project owner's medicine-first goal. (iv) C2 and C3 have thinner evidence of a gap *and* heavier or
smaller-than-required compute respectively.

## 3. Hypotheses (C1)

The closest prior work (gene-identity preprint) shows that a gene-lookup null scores 0.5 under
leave-gene-out *by construction*. That only rules out a lookup table. A model that sees the
wild-type protein but no mutation can still exceed 0.5 on unseen genes if "kinds of proteins"
carry a pathogenic prior. So:

- **H1 (shortcut exists).** A WT-only model (frozen ESM-2 mean embedding of the unmutated protein →
  predicts the variant label) gets AUROC > 0.5 on held-out homology clusters.
  *Falsified if* the cluster-bootstrap 95% CI includes 0.5.
- **H2 (what fine-tuning buys).** Standard BCE LoRA fine-tuning improves *pooled* AUROC over zero-shot
  LLR, but improves *within-gene* AUROC by less (i.e. it mostly learns gene-level priors).
  *Falsified if* the within-gene gain ≥ pooled gain (paired difference, cluster bootstrap CI).
- **H3 (proposed method).** A within-protein pairwise ranking loss (gene prior cancels out of the
  objective) improves within-gene AUROC over BCE fine-tuning, at the cost of cross-gene score
  comparability.
  *Falsified if* within-gene AUROC gain over BCE has a CI including 0.
- **H4 (clinical).** Evidence-strength thresholds do not transfer cleanly to unseen genes: the
  observed LR⁺ of variants assigned a PP3/BP4 level on held-out clusters falls short of the nominal
  LR⁺ (Pejaver Table 1) for at least some levels, and more so for a ranking-trained score (whose
  cross-gene comparability is not optimised) than for a BCE-trained one.
  *Operationalised as:* (a) **primary, own-model validation calibration** — for each fold, thresholds are fitted on the
  validation-slice predictions (saved at the best epoch) of *that same model*, whose clusters are disjoint from both its
  training and its test clusters, then applied to that fold's test predictions. This keeps each fold model on one score
  scale; calibrating on other folds' models mixes scales and would bias against the ranking-trained model, whose score
  offset is unconstrained. (b) **secondary, pooled-scales** — thresholds fitted on other folds' out-of-fold scores
  (reported only for baselines without validation predictions, labelled `_pooled_scales`; biased). For the zero-shot
  score (one model, one scale) cross-cluster calibration is legitimate. The "optimism of fitting thresholds on the same
  genes" is not measured; neither is model over-fit to its own training genes (training-set predictions are not saved).
  *Falsified if* the held-out observed LR⁺ meets the nominal LR⁺ at every level a method reaches.

A negative or mixed result on any of these is an acceptable outcome and will be reported as such.

## 4. Data

- **Source:** ProteinGym v1.3 clinical substitutions,
  `https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/clinical_ProteinGym_substitutions.zip`
  (3.3 MB, no login; HTTP 200 verified 2026-12-08).
- **Measured properties (this repo's environment, 2026-12-08):** 62,727 variants; 2,525 proteins;
  32,000 `Pathogenic` / 30,727 `Benign` (label column `DMS_bin_score`, string-valued); every
  protein has both classes; per-protein pathogenic fraction mean 0.42, SD 0.27;
  proteins with ≥5 / ≥10 / ≥20 variants: 2,164 / 1,530 / 809; 514 proteins longer than 1022
  residues; all 62,727 `mutant` strings parse and the WT residue matches `protein_sequence` at
  the 1-indexed position in 100% of cases.
- **Homology:** the protein IDs are RefSeq `NP_` accessions, not gene symbols, and there are no
  exact duplicate sequences, but 57 protein pairs share >50% of their 5-mers. So "leave-gene-out"
  must be cluster-level, not ID-level.
- **Caveats that bound every claim:**
  1. The set is near-balanced (51% pathogenic) and filtered by ProteinGym; it does **not** carry the
     clinical prior. Pejaver used P(Path)=0.0441. ECE/Brier here are *not* clinical calibration;
     LR⁺ is the quantity that can transfer (assuming class-conditional score distributions stay
     fixed, which gene shift may violate — that is H4).
  2. ClinVar labels are noisy and submitter-biased; ESM-2 pretraining on UniRef50 includes human
     proteins, so "unseen" means unseen *labels*, not unseen *sequences*.
  3. Whether ProteinGym's clinical set excludes variants from other predictors' training data is
     not something I verified.

## 5. Split strategy (leakage-proof)

1. **Primary: MMseqs2 clusters at 30% sequence identity** (`cluster.method: mmseqs`, run on Colab; the code path
   was not executable locally and is exercised only by the notebook's smoke step). **Fallback only if MMseqs2 cannot be
   installed: a k-mer containment graph**, which I measured on the full data: at k=5, containment ≥0.5 it yields 2,478
   clusters for 2,525 proteins (47 proteins merged; even 3-mers give 2,366). That removes near-duplicate proteins/isoforms
   but is **not** homology clustering, so a run using it must be reported as "near-duplicate-filtered", not "homology-split".
   Outputs live in separate directories per clustering (`<out>/mmseqs`, `<out>/kmer`) so cached predictions never mix.
   When MMseqs2 is primary, the cheap baselines (WT-only, GBM) are re-run under k-mer as a sensitivity check for H1.
2. 5-fold `GroupKFold` over clusters, with the fold assignment shuffled by seed.
3. pytest asserts zero cluster overlap between any train/test pair, and that no protein ID appears
   on both sides.
4. Confidence intervals: **bootstrap resampling clusters**, not variants.

## 6. Metrics

- **Pooled AUROC = AUROC computed within each held-out fold, then averaged over folds** (and seeds). Concatenating out-of-fold
  predictions is reported only as a secondary column (`pooled_auroc_concat`): each fold has its own model/score scale, so
  concatenation adds a between-fold signal. A local smoke run showed it: the constant-prior null scored 0.376 concatenated, 0.500 fold-wise.
- AUPRC on held-out folds (concatenated; same caveat).
- **Within-gene AUROC**: mean over proteins with ≥ n variants of each class (report n_min=3 and 5,
  with the number of eligible proteins stated; also the variant-weighted mean).
- Per-gene AUROC dispersion (small genes are noisy; with median 12 variants/protein, per-gene values
  are not reliable individually).
- Brier / reliability curves *with the prior caveat above*.
- ACMG evidence: Pejaver-style local LR⁺ → PP3/BP4 level (Section 8); fraction of variants reaching
  each level; observed vs nominal LR⁺ on held-out clusters.
- 3 seeds (seed changes fold assignment *and* initialisation), mean ± std across seeds plus cluster-bootstrap CIs.

## 7. Models

Baselines:

| ID | Model | Purpose |
|---|---|---|
| B0 | Training-fold prevalence (a constant) | Sanity null; exactly 0.5 fold-wise (tested: `test_evaluation_foldwise.py`) |
| B1 | **WT-only** frozen embedding → logistic / GBM | Tests H1 (gene-level shortcut) |
| B2 | Zero-shot ESM-2 LLR (35M / 150M / 650M; masked-marginal) | Strong, label-free baseline |
| B3 | GBM on LLR + BLOSUM62 + relative position + hydrophobicity/volume deltas (+WT-embedding PCs as a separate row) | Strong tabular baseline |
| B4 | Frozen backbone + learned head on [LLR, h_pos, aa embeddings] | Separates "head" from "LoRA" |
| B5 | Vanilla LoRA, BCE | Standard adaptation (tests H2) |

Proposed (M): LoRA on ESM-2 (150M main; 650M as a single-seed scale check), one backbone pass per
protein window, variant head on [LLR_wt-marginal, h_pos, E_wt, E_mut], loss = within-protein
pairwise logistic ranking (+ optional BCE term). Ablations: BCE only vs rank only vs BCE+rank;
gene-balanced weights; no-LLR-feature; frozen (B4).

Third-party supervised predictors trained on ClinVar-like labels (e.g. AlphaMissense, REVEL) are
excluded from the headline comparison as circular; if shown at all, they will be labelled as such.

**Efficiency design:** one forward pass per protein window gives logits and hidden states at every
mutated position (~2.5k–3k passes per epoch instead of ~62k). Proteins >1022 tokens are tiled with
overlapping windows, each variant assigned to the window where it is most central. The
wt-marginal LLR used in training is an approximation of masked-marginal scoring; zero-shot B2 uses
the masked-marginal (one inference pass per variant position) since it is inference-only.

## 8. ACMG evidence transfer (H4)

Constants read from Pejaver et al. 2022 (AJHG 109:2163, PMC9748256) via a fetched copy of the paper
text (supplement not read): P(Path)=0.0441; LR⁺ per strength — PP3 supporting 2.406, moderate
5.790, strong 33.53, very strong 1,124; BP4 reciprocals; posterior
P(path|s)=lr⁺(s)·P/((lr⁺(s)−1)·P+1); thresholds taken where the one-sided 95% bootstrap bound of the
local lr⁺ stays beyond the target for all more-extreme scores (Eq. 8–9). The paper's local-window
rule (≥100 variants per window, ≥3% of a gnomAD reference set) needs a gnomAD set that I do *not*
have here; my version uses a fixed minimum count of variants per window and benign-class reweighting
to the prior, and is a **simplified re-implementation, not a reproduction** — this will be stated in
the README. Two calibrations compared on held-out clusters: (a) fit on the training clusters'
own scores, (b) fit on out-of-fold scores of the *other* held-out folds.

## 9. Estimated compute (UNMEASURED — to be replaced with smoke-test and Colab numbers)

Back-of-envelope only: ESM-2 150M ≈ 1.5 min/epoch/fold on an A100 (assuming ~3k windows × ≤1022
tokens at ~30 windows/s); 650M ≈ 4–5× that.

| Block | Runs | Est. A100 time |
|---|---|---|
| Zero-shot LLR (3 sizes, masked-marginal; ~60k unique (protein, position) passes of up to 1,022 tokens each) | 3 | 0.5–1.2 h (revised up after a local CPU smoke run showed the per-position cost is not negligible; `baselines.zero_shot_context: 512` roughly halves it) |
| B1/B3/B4 (frozen features cached once + sklearn) | 5 folds × 3 seeds | 0.2 h |
| B5 + M (150M, 3 epochs, 5 folds × 3 seeds) | 30 | 1.2–1.6 h |
| Ablations (3, one seed) | 15 | 0.6 h |
| 650M scale check (1 seed) | 5 | ~1 h (optional) |
| **Total** | | **≈ 2.6–4.6 h on an A100 (inside the 1.5–5 h budget but close to its top; an L4 is likely 2–3× slower and would exceed it unless `zero_shot_context`, epochs or the 650M scale check are cut — see Risks). All numbers here are guesses until the Colab smoke test measures them.** |

## 10. Success / falsification summary

- **Success:** a quantified, CI-backed answer to H1–H4, a working reproducible pipeline, and an honest
  decomposition of pooled vs within-gene performance.
- **The proposed method "wins" only if** its within-gene AUROC beats B2-650M zero-shot *and* B5 with
  non-overlapping-from-zero paired cluster-bootstrap CI. If zero-shot LLR wins, that is the finding.
- **Hard stop rule:** at most 2 targeted iterations, logged in `DECISION_LOG.md`.
- Compute numbers in §9 are replaced by the measured values from `scripts/probe_cost.py` (notebook step 7) and `results/run_costs.csv` / `stage_times.tsv`.

## 11. Risks

- Within-gene AUROC is noisy for small genes (see Section 6).
- L4 (24 GB) is slower than A100; the L4 preset lowers batch size and may need `--max_epochs 2` to stay in budget.
- k-mer homology clustering is weaker than MMseqs2 (Section 5).
- Python 3.14 locally vs Colab's Python: requirements are pinned for Colab's interpreter, not the local one.


## 12. Lean run (the plan that is actually executed) — amendment of 2026-12-08

**Why.** After measuring real T4 speeds (5-fold x 3 seeds x 3 epochs x 6 experiments ~ 27 h; 650M zero-shot alone ~ 3.8 h) and finding
L4/A100 unavailable, the project owner asked for a version that finishes in about 4-5 h. The hypotheses H1-H4, the data, the
MMseqs2 cluster split, the metrics and the falsification rules are **unchanged**. Only the compute envelope shrinks
(`configs/lean.yaml`, `scripts/run_all.sh <out> t4_16gb+lean`):

| Item | Full plan | Lean run | Consequence |
|---|---|---|---|
| CV | 5-fold, 3 seeds | **3-fold**, 3 seeds | each model trains on ~67% (not 80%) of the clusters; wider CIs |
| Fine-tuning | 3 epochs | **1 epoch** (identical budget for every LoRA variant) | models may be under-trained; H2/H3 comparisons are at equal, small budget |
| Zero-shot baseline | ESM-2 35M / 150M / 650M | **150M only** (the fine-tuned backbone) | no scale curve; the strongest zero-shot model (650M) is NOT evaluated |
| Neural experiments | lora_bce, lora_rank, frozen_head + 3 ablations | **lora_bce, lora_rank** (3 seeds) + **abl_genebce, abl_nollr** (seed 0) | no frozen-backbone baseline (B4), no BCE+rank ablation |
| GBM grid | 16 configs | 4 configs | slightly less tuned tabular baseline |
| k-mer sensitivity re-run of H1 | yes | skipped | H1 is reported under MMseqs2 only |

Estimated cost (from measured T4 throughput of 112 variants/s and 0.248 s/position for the 650M model; the 150M zero-shot time is
extrapolated, not measured): ~2.1 h LoRA main + ~1.1 h zero-shot + ~0.7 h ablations + ~0.6 h baselines/evaluation = **~4.5 h, ~6 compute
units at 1.32 units/h**. The full plan remains documented above but is **not executed**.


## 13. Outcome of the lean run (2026-12-08/09) — verdicts on the pre-registered hypotheses

All numbers are in `results/` (generated by `scripts/evaluate.py`; nothing typed by hand). Split: MMseqs2 30% identity, 1,840 clusters, 3-fold x 3 seeds.

| Hypothesis | Pre-registered falsification rule | Result | Verdict |
|---|---|---|---|
| H1 WT-only beats chance | CI includes 0.5 | pooled AUROC 0.674 [0.650, 0.697] | **supported** |
| H2 fine-tuning gains more pooled than within-gene | within-gene gain >= pooled gain | +0.094 vs +0.071 (point estimates; difference of gains **not** formally tested) | **directionally supported** |
| H3 rank loss improves within-gene AUROC over BCE | gain CI includes 0 | +0.001 [-0.001, 0.002] | **falsified** |
| H4 thresholds over-claim on unseen genes | held-out LR+ meets nominal at every reached level | all levels meet nominal (own-model validation calibration) | **falsified on this benchmark** |

**The proposed method did not win** (rule in section 10: it must beat BCE with a CI excluding 0; it ties on within-gene and loses on pooled AUROC).

**Error-driven iteration (section 10 allowed <= 2): none was run, deliberately.** Diagnostics from the existing artifacts: (i) rank loss ties BCE on the
metric it targets (within-gene +0.001), so there is no within-gene deficit to repair; (ii) its pooled deficit (-0.009) is the expected cost of no longer
training cross-gene comparability, not a bug; (iii) ablations: gene-balanced BCE = BCE (within-gene -0.001 [-0.002, 0.001]) and dropping the LLR input costs
-0.012 within-gene, i.e. the zero-shot signal is doing real work and re-weighting does not unlock more. No hypothesised change would reverse the verdict
within the lean budget, and further GPU time would be spent on a result already inside its CI. The negative result is reported as is.

Deviations that qualify every verdict are in section 12 and in the README limitations (1 epoch, 3-fold, 150M only, single-seed ablations, simplified ACMG).
