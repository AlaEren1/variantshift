# variantshift — do fine-tuned protein language models learn *variants* or *genes*?

> **Status: code complete and locally tested; full-scale training on Colab Pro has NOT been run yet.**
> The results section below is intentionally empty. No number in this repository is a result until
> it appears in `results/` produced by `scripts/evaluate.py`.

## The problem

Missense variants (single amino-acid changes) are classed pathogenic or benign using tools whose
continuous scores are mapped to ACMG/AMP evidence strength (PP3 / BP4). Two things make published
ClinVar-based numbers hard to trust:

1. **Gene identity leaks.** Genes differ enormously in their pathogenic fraction, so a model that
   merely recognises *which protein* it is looking at scores well. A 2026 preprint (bioRxiv
   2026.08.21.746180; I read only the abstract) argues this dominates ClinVar benchmarks. A gene-lookup
   null scores exactly 0.5 under leave-gene-out — but that only rules out a lookup table, not a model
   that sees the unmutated protein and learns "this *kind* of protein tends to carry pathogenic variants".
2. **Evidence strength is calibrated on genes the tool has seen**, but clinics apply it to new ones.

## Questions (full text and falsification criteria: `RESEARCH_PROPOSAL.md`)

* **H1** A WT-only model (protein embedding, no mutation) beats chance on held-out homology clusters.
* **H2** Standard LoRA fine-tuning improves pooled AUROC over zero-shot ESM-2 LLR more than it improves
  *within-gene* AUROC (it mostly learns gene priors).
* **H3** A within-protein pairwise ranking loss (invariant to per-gene offsets) improves within-gene AUROC.
* **H4** PP3/BP4 thresholds fitted on some genes over-claim evidence on unseen genes.

Any of these may turn out false; that is a valid outcome.

## Method

* **Data:** ProteinGym v1.3 clinical substitutions (ClinVar-derived): 62,727 missense variants,
  2,525 proteins, 32,000 pathogenic / 30,727 benign (counts measured by this repo's loader).
* **Split:** proteins → clusters (**MMseqs2 at 30% identity** on Colab; fallback = k-mer containment, which I measured to
  merge only 47 of 2,525 proteins, i.e. near-duplicate filtering, not homology clustering) →
  grouped 5-fold CV over **clusters** × 3 seeds. A test asserts zero protein or cluster overlap for
  every seed and fold. A cluster-level slice of the training clusters (never the test fold) selects the epoch.
* **Models:** B0 constant prior · B1 WT-only embedding · B2 zero-shot ESM-2 masked-marginal LLR (35M/150M/650M) ·
  B3 tuned GBM on LLR + BLOSUM62/physico-chemical features (and a no-PLM version) · B4 frozen backbone + head ·
  B5 LoRA-ESM-2-150M with BCE · **M** the same with a within-protein ranking loss · ablations.
  One backbone pass per protein window scores all its variants; the head sees `[hidden state at the
  mutated residue, WT/mutant embeddings, LLR]` and starts exactly at the zero-shot ranking.
* **Metrics:** pooled AUROC (computed within each held-out fold, then averaged; concatenated out-of-fold AUROC is a caveated secondary column) and AUPRC; **within-gene AUROC** (mean over proteins with ≥3 variants per class);
  every CI is a **cluster bootstrap** (variants of one protein are correlated). ECE/Brier are reported with
  the caveat that this benchmark is ~51% pathogenic, not the clinical prior.
* **ACMG transfer:** thresholds are fitted per fold on that same model's validation predictions (own score scale), then applied to its held-out clusters. A *simplified* Pejaver-et-al.-2022-style local LR⁺ → PP3/BP4 mapping (constants read from
  the paper's text; supplement unread; no gnomAD set, so the window rule differs). It is a re-implementation,
  **not** a reproduction of their calibration.

## What is actually run: the *lean* configuration
Compute was limited (Colab Pro, ~195 units, T4-class GPU), so the executed version is `configs/lean.yaml`: **3-fold** grouped CV x 3 seeds,
**1 epoch** of LoRA fine-tuning, zero-shot baseline with **ESM-2 150M only**, two ablations on one seed, no frozen-backbone baseline.
Hypotheses and the split are unchanged; the deviations and their consequences are tabulated in `RESEARCH_PROPOSAL.md` section 12.
Under-trained models and the missing 650M baseline are limitations, not hidden choices.

## Results

*Pending — to be filled from `results/main_table.csv`, `results/paired_diffs.csv`,
`results/acmg_transfer.csv`, `results/run_costs.csv` after the Colab run.*

## Reproduce

Local tests (CPU, ~1.5 min; downloads a 31 MB tiny ESM-2 once):

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch                                          # or the CPU wheel index
pip install -r requirements.txt && pip install -e .
python -m pytest -q
```

Colab Pro (lean run, T4, ~4.5 h): open `notebooks/run_colab_pro.ipynb`, choose a GPU runtime, run the cells in order
(mount Drive → get code → install → pytest → smoke → full run → download `results/` + `assets/`).
Equivalent CLI: `bash scripts/run_all.sh <output_dir_on_drive> t4_16gb+lean` (full plan: `a100_40gb` or `l4_24gb`, no `+lean`).
Everything is resumable after a disconnect.

## Limitations (known before any result exists)

* ClinVar labels are noisy and submitter-biased; this set is class-balanced by curation, so
  absolute probabilities and ECE are not clinical. Only LR⁺-type quantities can transfer.
* "Unseen" means unseen *labels*: ESM-2 pretraining included human proteins.
* If MMseqs2 is unavailable the split only removes near-duplicate proteins and remote paralogs span folds; the output
  directory name (`kmer` vs `mmseqs`) records which one a result used.
* Per-gene AUROC is noisy (median 12 variants per protein); only means over many genes are interpretable.
* Neural models train on ~90% of the training clusters (10% held out for epoch selection); baselines use 100%.
* A benchmark result is not a clinical claim: nothing here is validated for diagnostic use.

## Layout

`src/variantshift/` library · `scripts/` CLIs · `configs/` YAML (base, GPU presets, experiments) ·
`tests/` pytest · `notebooks/run_colab_pro.ipynb` thin runner · `DECISION_LOG.md` · `RESEARCH_PROPOSAL.md`.
