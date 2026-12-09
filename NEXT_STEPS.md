# Next steps: how to improve this project later

State at tag `v0.1-lean-run` (2026-12-09). Everything below is a plan, not a result: nothing in this file has been run.

## What exists
- Full pipeline, 59 passing tests, lean run (T4, ~4 h, ~5.5 Colab units) with results in `results/`, figures in `assets/`.
- Raw per-variant predictions, validation predictions, split file and logs from the lean run are NOT in git (61 MB).
  They are attached to the GitHub release `v0.1-lean-run` as `runs_lean.zip`. Unzip into `runs_lean/` to re-run
  `scripts/evaluate.py` and `scripts/make_figures.py` without any GPU time.
- No model checkpoints were kept. Retraining is needed for anything that requires weights.

## Weaknesses to fix, in order of value per compute unit
1. **Single-seed ablations (seed 0 only).** Run `abl_genebce` and `abl_nollr` for seeds 1 and 2, so the ablation rows carry
   the same CIs as the main rows. Roughly 2 x 3 folds x ~7 min on a T4.
2. **H2 is only directional.** Add a paired test of (pooled gain - within-gene gain) in `evaluation.py` with a cluster
   bootstrap, and a regression test for it. No GPU needed.
3. **1 epoch only.** Try 3 epochs with `best.pt` selection on the validation clusters (config already supports it).
   Check first whether the validation curve was still rising.
4. **No larger zero-shot baseline.** Add ESM-2 650M zero-shot (needs a bigger GPU or fp16 on L4; ~34 min for 150M on T4,
   expect several times that for 650M). This tests whether LoRA-150M beats a larger frozen model.
5. **5-fold instead of 3-fold** (full plan in `RESEARCH_PROPOSAL.md`; `configs/base.yaml` already has it).
6. **External validation.** The set is a curated, ~51% pathogenic ProteinGym/ClinVar subset. A realistic prevalence set
   (for example a later ClinVar release restricted to variants added after the ESM-2 training cutoff, with the same
   cluster-level exclusion) would be the strongest upgrade and the one that matters for the ACMG question (H4).
7. **ACMG simplification.** The Pejaver et al. re-implementation is simplified (see README limitations). Replace the fixed
   prior with a prevalence-adjusted one before making any claim about clinical use.

## Procedure that worked on Colab (and the traps)
- Preset `t4_16gb+lean`; `bash scripts/run_all.sh <out> t4_16gb+lean`. Run it in the Colab terminal with `nohup`; the browser tab can freeze, the job survives.
- Colab silently falls back to T4 when L4/A100 are unavailable. Check the status bar before spending units.
- Never use bf16 on a T4 (the code already refuses it).
- Chrome blocks Google pop-ups, so Drive mount can hang. Zip the repo with `scripts/package_repo.py`, upload it, download results via the Files panel.
- Write LF line endings (Windows Python writes CRLF and breaks `run_all.sh`). `.gitattributes` and tests guard this.
- Pooled AUROC must be computed fold-wise. Calibrate ACMG thresholds on each model's own validation predictions.

## Open decision for the owner
The GitHub repo is still **private**. To publish: `gh repo edit AlaEren1/variantshift --visibility public --accept-visibility-change-consequences`. A LICENSE file has not been chosen.

## Credits
188.82 Colab units remained after the lean run; no session is active.
