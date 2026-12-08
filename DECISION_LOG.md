# DECISION_LOG

Chronological. Entries state what was decided, why, and what was *measured* vs assumed.

## 2026-12-08 — Phase 0: environment
- Local machine: GTX 1650 (4 GB), i5-10200H (4C/8T), 7.8 GB RAM, Python 3.14.6, no torch preinstalled,
  no `py` launcher. → **Mode B** (design for Colab Pro; run Phases 1–3 locally; pause after Phase 3).

## 2026-12-08 — Phase 1: project selection
- Searched four sub-areas (perturbation, ECG, molecular scaffold OOD, variant effect). Molecular scaffold
  OOD conformal looked crowded (multiple 2026 papers) → not proposed.
- Selected C1 (gene-shift-robust missense pathogenicity). See `RESEARCH_PROPOSAL.md`.
- **Dead end / bug caught:** my first data-probe compared labels to `'1'`; labels are the strings
  `Pathogenic`/`Benign`, so it printed "per-protein pos-rate mean 0.00". Recomputed with correct labels:
  all 2,525 proteins have both classes. Lesson: never trust a summary stat that looks degenerate.
- Advisor review changed the proposal: added the WT-only (gene-feature-only) baseline, within-gene
  metrics, cluster-level bootstrap CIs, homology clustering instead of ID-level splits, one-pass-per-protein
  compute design, and the caveat that the set is not prior-representative.
- Pejaver 2022 constants were fetched by a subagent from PMC; supplement unread. The relation
  c^(1/8)=2.406 for c=1124 checks out arithmetically; this is enforced in a unit test.

## 2026-12-08 — Phases 2-3: protocol + code
- **Environment:** local venv = Python 3.14.6, torch 2.15.0+cpu, transformers 5.27.0, peft 0.22.0, scikit-learn 1.9.1.
  `requirements.txt` pins only transformers/peft exactly (API-critical); numeric libs are lower bounds so Colab's
  preinstalled stack is not force-reinstalled. Not verified on Colab's Python — to be confirmed by the notebook's pytest cell.
- **Bug caught by tests:** `parse_mutant("R29")` accepted a digit as the mutant residue (fixed: both ends must be letters).
- **Bug caught by review:** `assign_levels` benign branch was convoluted; rewritten with separate path/benign arrays and a
  refusal to claim either when fitted thresholds cross.
- **Hardening:** `load_state_dict(strict=False)` would silently resume with untrained weights on a key mismatch →
  `ESMVariantModel.load_trainable` requires an exact key match (tested). DataLoader lambda collate → `functools.partial`
  so `num_workers>0` works with spawn.
- **Test that was silently skipped:** the independent zero-shot recomputation skipped when the first variant sat in a long
  protein; it now selects a short protein and asserts one exists.
- **Config merge semantics:** dicts merge, lists replace. The smoke preset therefore could not *replace* the zero-shot
  model dict and launched real 35M/150M/650M ESM-2 on CPU (killed). Fixed with `baselines.zero_shot_use` (a list).
- **Compute re-estimate:** masked-marginal zero-shot needs one pass per unique (protein, position) of up to 1,022 tokens;
  proposal estimate raised (0.3-0.6 h -> 0.5-1.2 h). Still unmeasured. Knob: `baselines.zero_shot_context`.
- **Design choices to remember:** (i) epoch selection uses a 10% cluster-level slice of the *training* clusters, criterion =
  mean(pooled, within-gene AUROC), never the test fold; (ii) neural models therefore see ~10% less training data than baselines;
  (iii) long proteins are tiled into overlapping 1,022-token windows, and within-protein pairs in the rank loss only form
  inside one window; (iv) the training-time LLR is the cheaper wt-marginal, the zero-shot baseline uses masked-marginal.
- **H4 scope change:** "in-sample" calibration means thresholds fitted+evaluated on the same out-of-fold scores; it does not
  measure model over-fit because training-set predictions are not saved. Proposal text updated accordingly.
- **Smoke run #2 (CPU, 8M model, 60 proteins) did NOT complete.** Baselines B0-B3 finished (all 3 folds); `lora_bce` finished
  3/3 folds; the next child (`lora_rank` train.py) exited with 0xC0000142 (STATUS_DLL_INIT_FAILED) at startup, with no
  Python traceback and no output dir, while ~0.8 GB RAM was free and Claude Code had reported memory pressure. Most likely cause:
  resource exhaustion at process launch (NOT proven). Not a demonstrated code bug: the rank path is covered by passing unit tests.
  My first report ("died at the first training fold") was wrong - the process was still alive and slow, and I corrected it.
  `evaluate.py` and `make_figures.py` have therefore NOT yet been run through the CLI. Action: smoke preset now uses
  `data.max_tokens: 256`; re-run only when the user asks / memory is free. The `test_pooled_auroc` values printed by the
  smoke folds are plumbing checks on 60 proteins / 1 epoch and are not results.

## 2026-12-08 — smoke run #3 (CPU, 8M, 60 proteins, max_tokens 256): COMPLETED, exit 0
- All 18 neural folds + baselines + `evaluate.py` + `make_figures.py` ran through the real CLI (10 min 20 s wall on the
  i5-10200H; this is NOT a GPU timing and says nothing about Colab). The 0xC0000142 crash of run #2 did not recur with
  `max_tokens: 256`; RAM was still tight (~0.8 GB free), so the cause is consistent with memory exhaustion but not proven.
- **Bug found by the smoke run:** the constant-prior null B0 had pooled AUROC 0.376, not 0.5. Cause: out-of-fold predictions
  from different fold models were concatenated before computing one AUROC, so fold-specific offsets became signal.
  Fix: pooled AUROC is now computed per test fold and averaged (`fold_auc`); concatenated AUROC kept as `pooled_auroc_concat`.
  Effect on the smoke numbers was several AUROC points for neural models (e.g. lora_bce 0.748 concat vs 0.790 fold-wise),
  so the unfixed code would have biased the real results. Regression test added; proposal and README updated.
- The smoke metric values (e.g. lora_rank < lora_bce here) are from 60 proteins / 1 epoch / 8M params and must not be
  read as evidence for or against any hypothesis.

## 2026-12-08 — pre-handoff review (advisor) -> changes before any GPU time is spent
- **Split strength was overstated.** Measured on the full data: k=5, containment>=0.5 -> 2,478 clusters / 2,525 proteins (47 merged);
  k=5 >=0.2 -> 2,336; k=3 >=0.5 -> 2,366. The k-mer graph is a near-duplicate filter, not homology clustering. Decision: MMseqs2
  (30% id) is the primary clustering on Colab (`CLUSTER=auto` picks it if installed), k-mer is the labelled fallback + a
  sensitivity run of the cheap baselines. Per-clustering output dirs. The mmseqs code path cannot run locally (Windows): the
  notebook smoke step exercises it on 60 proteins; the TSV parser is unit-tested.
- **ACMG calibration scale bug (same class as the fold-wise AUROC bug).** Thresholds fitted on other folds' models mix score
  scales. Now: per-fold calibration on that model's own validation predictions (`val_preds.csv` saved at the best epoch);
  the old scheme is kept only as `_pooled_scales` for baselines and for the single-scale zero-shot score.
- **Config fingerprints** in DONE.json / last.pt / best.pt / zero-shot cache: a mismatch raises `ConfigMismatch` instead of
  silently mixing configs (this had bitten me by hand when I deleted a stale `lora_bce`). Speed-only keys are excluded.
- **Zero-shot partial saves** (`partial.npz`) so a disconnect during the 650M pass does not lose it. Bug found by its test:
  `np.load` kept the npz handle open, so cleanup failed on Windows; now read in a context manager.
- **Costs:** baselines now write COST.json (wall time, GPU, VRAM); `run_all.sh` records per-stage times; `run_costs.csv`
  collects DONE.json + COST*.json. New `scripts/probe_cost.py` (notebook step 7) measures 1 LoRA fold x 1 epoch at real
  settings + zero-shot timing, into a separate dir.
- **Handoff hygiene:** not a git repo -> `scripts/package_repo.py` builds `variantshift_repo.zip` (no .venv/data/runs/logs/checkpoints);
  `.gitignore` extended. No git init / commit has been made.
- **Smoke run #4 (fresh dir, k-mer fallback, all changes above): exit 0, 12 min 23 s CPU wall** (download 4 s, baselines 146 s,
  neural 569 s, evaluate 21 s, figures 3 s). It confirmed: null_prior fold-wise pooled AUROC = 0.5; val_preds.csv written; COST.json
  for zero-shot/WT-embeddings/GBM; stage_times.tsv; run_costs.csv covers baselines. It could NOT exercise the non-empty own-model
  ACMG path (smoke validation slices are 39-164 variants -> no evidence level reached; unit test with a real signal covers it).
  Found + fixed: a method reaching no level silently produced no rows -> now an explicit `none_reached` row.
- Final pre-handoff state: 49 pytest tests (see last run), CLI smoke OK. NOT verified anywhere: the MMseqs2 install/run on Colab,
  bf16/fp16 behaviour, real VRAM/time, the notebook itself, requirements on Colab's Python.

## 2026-12-08 — first real GPU measurements on Colab Pro (probe_cost.py; NOT results)
- **Colab CPU validation (free):** pip install OK on Colab Python 3.13; **49 pytest tests passed (93 s)**; `apt install mmseqs2`
  works (15-6f452+ds-2); MMseqs2 split on the full data: **1,840 clusters for 2,525 proteins, 1,059 proteins in multi-protein
  clusters, largest cluster = 3.1% of variants** (k-mer fallback merged only 47). The 12-minute tiny-model smoke cell was skipped there
  (it checks nothing the local smoke did not, apart from MMseqs2, which the split check covered).
- **Bug found by the T4 probe:** `pick_precision` chose bf16 on a T4 because `torch.cuda.is_bf16_supported()` is True for
  *emulated* bf16 (13 GB VRAM, very slow). Fixed: bf16 only for compute capability >= 8; regression test added. T4 now uses fp16.
- **T4 (fp16, 1 LoRA fold x 1 epoch, full data, batch_windows=2):** epoch 416 s, 112 variants/s, fold overhead 48 s, peak VRAM 5.5 GB,
  train loss finite (0.300). Zero-shot ESM-2-650M, 1,022-token context: 0.248 s/position (300 positions, includes model load) ->
  ~3.8 h for the 54,681 mask positions. Extrapolated full job: ~21.6 h neural (3 epochs, frozen-head counted at LoRA cost, upper bound)
  + ~5 h zero-shot = **~27 h -> rejected** (longer than a session).
- **L4 (bf16, 600-protein subset, batch_windows=4):** 218 variants/s (1.95x T4), 0.117 s/position zero-shot-650M (2.1x), peak VRAM 10.2 GB.
  Extrapolated full job at 3 epochs ~11 h neural + ~2.5 h zero-shot = ~13.6 h; at 2 epochs ~9.5 h.
- **Live Colab accounting (resource panel, measured):** 194.34 compute units available after ~0.7 units spent in total;
  **L4 usage rate = 2.73 units/hour**. T4 and A100 rates were not read. Estimated L4 full run: ~26 units (2 epochs) to ~34 units (3 epochs).
- **Decision (user rule: start at T4, step up one rung only if needed):** T4 infeasible -> **L4**. A100 not needed and not measured.
  **Budget deviation:** `train.epochs=2` instead of the pre-registered 3, to fit one session (~9.5 h); logged as a limitation.
- The probe's validation AUROCs (~0.91 after one epoch on a small validation slice) are NOT reported as results: they come from a
  1-epoch timing run and a ~10% cluster slice used only for epoch selection.

## 2026-12-08 (evening) — GPU availability on the launch attempt
- Tried to connect an L4 twice and an A100 once; Colab reported "The selected GPU type was not available" and silently attached a
  **T4** each time (L4 attempts: T4 High-RAM; A100 attempt: standard-RAM T4). Every fallback runtime was deleted immediately; the long
  run was NOT started on a fallback GPU. Final state: 0 active sessions, 194.31 compute units available (~0.7 spent in total so far).
- Measured live rates (Colab resource panel): **L4 High-RAM 2.73 u/h, T4 High-RAM 2.17 u/h, T4 standard 1.32 u/h.** A100 not read.
  Cost per job therefore favours L4 (2x T4 speed for 1.26x the High-RAM T4 rate), but standard-RAM T4 is the cheapest per hour:
  ~19-20 h x 1.32 = ~26 units at epochs=2 (two sessions), similar cost to L4 (~26 units, ~10 h) with twice the wall time.

## 2026-12-08 — scope decision: LEAN run on a T4 (user request: ~4-5 h, still repo-worthy)
- The user asked for a simpler version finishing in 4-5 h instead of ~20-27 h. Chosen: keep the same project/code/split and shrink only the
  compute envelope (`configs/lean.yaml`, `configs/t4_16gb.yaml`; `run_all.sh ... t4_16gb+lean`). Rejected: starting a different project
  (would discard the tested pipeline and the measured numbers).
- Cost model (T4 measured: 112 variants/s; k-fold data passes per method-seed = k-1 full passes): 5-fold x 2 epochs ~ 15 h for the main pair
  vs 3-fold x 1 epoch ~ 2.1 h. 650M zero-shot (3.8 h) replaced by 150M (~1.1 h, extrapolated). Total ~4.5 h ~ 6 units at 1.32 u/h.
- Honest costs of the reduction: 1 epoch may under-train; 3-fold trains on less data; no 650M/35M baselines; no frozen-head baseline.
  All listed in RESEARCH_PROPOSAL.md section 12 and the README so no reader can mistake this for the full plan.
- Verified: 4 new config tests; baseline stage run through the real CLI with lean settings on the smoke subset (exit 0).

## 2026-12-08/09 — the lean run: execution log and outcome
- **Launch problems solved autonomously (user delegated all decisions):**
  1. Drive: Colab's Drive-mount needs a Google pop-up; Chrome blocked pop-ups (same cause as the GitHub-authorisation error at the start), so the cell hung.
     Decision: no Drive. Run detached from the VM terminal, take results out as a browser download of a small zip, release the GPU afterwards.
     Accepted risk: a VM loss would cost ~5 units. It did not happen; the browser link dropped once (page showed "Connecting"), the VM and job were unaffected.
  2. First launch failed in seconds: `set: pipefail: invalid option name` = **CRLF line endings** in `run_all.sh` (a Python rewrite on Windows).
     Fixed at the root: LF normalisation of 37 files, `.gitattributes`, LF-writing packager, 2 regression tests. Relaunch worked.
  3. GPU choice: L4 unavailable x3 and A100 x1 (Colab silently falls back to a T4) -> ran on T4 standard RAM (1.32 u/h) with the lean plan.
- **Run:** Tesla T4, fp16, MMseqs2 (apt `mmseqs2 15-6f452+ds-2`); stages: download 37 s, baselines 2,488 s, neural 10,688 s, evaluate 1,091 s, figures 3 s =
  **3.97 h**; compute units 194.31 -> 188.82 (**~5.5 units** for the run, ~6.2 for the whole project incl. probes and failed attempts). Exit code 0.
  Results downloaded (14,627,890 bytes, size verified), GPU runtime deleted (0 active sessions).
- **Findings:** see README and RESEARCH_PROPOSAL.md section 13: H1 supported, H2 directionally supported, H3 falsified, H4 falsified on this benchmark.
- **No further iterations** (rationale in section 13). Pooled AUROC is fold-wise throughout; `pooled_auroc_concat` kept as a caveated column.
- **Figure fixes before publishing:** legend moved off the B1 row; ACMG figure annotated with the PP3-above / BP4-below reading rule.
