#!/usr/bin/env bash
# End-to-end, resumable pipeline. Safe to re-run after a Colab disconnect: finished folds are skipped,
# interrupted folds resume from last.pt, the zero-shot pass resumes from partial.npz. A cached artifact whose
# config no longer matches is REFUSED (change the config -> use a fresh output directory).
#
#   bash scripts/run_all.sh <output_dir> <preset[+preset]: a100_40gb|l4_24gb|t4_16gb|smoke, + lean> [extra --set overrides...]
#   e.g. bash scripts/run_all.sh /content/drive/MyDrive/variantshift_runs a100_40gb
#
# Env:  CLUSTER=auto|mmseqs|kmer   (auto: mmseqs if installed, else k-mer with a loud warning)
#       SENSITIVITY=1|0            (also run the cheap baselines under k-mer when the primary is mmseqs)
# Everything is written under <output_dir>/<cluster_method>/ so cached predictions never mix clusterings.
set -euo pipefail
OUT="${1:?output dir (use a Google Drive path on Colab)}"
PRESET="${2:?preset: a100_40gb | l4_24gb | smoke}"
shift 2
EXTRA=("$@")
cd "$(dirname "$0")/.."

CLUSTER="${CLUSTER:-auto}"
if [ "$CLUSTER" = "auto" ]; then
  if command -v mmseqs >/dev/null 2>&1; then
    CLUSTER=mmseqs
  else
    CLUSTER=kmer
    echo "WARNING: mmseqs not found -> using k-mer containment, which only removes near-duplicate proteins" >&2
    echo "         (about 47 of 2,525 proteins merge). This is NOT homology clustering; results must say so." >&2
  fi
fi
RUN="$OUT/$CLUSTER"
mkdir -p "$RUN"
CFG=(configs/base.yaml)
IFS='+' read -ra _PRESETS <<< "$PRESET"   # e.g. t4_16gb+lean = GPU preset + lean preset
for _p in "${_PRESETS[@]}"; do CFG+=("configs/${_p}.yaml"); done
SET=(--set "cluster.method=$CLUSTER" "${EXTRA[@]}")
echo "cluster method: $CLUSTER | run dir: $RUN | preset: $PRESET"

stage() {  # stage <name> <command...>: wall-clock per stage, appended to stage_times.tsv (survives reruns)
  local name="$1"; shift
  local t0 t1; t0=$(date +%s)
  "$@"
  t1=$(date +%s)
  printf '%s\t%s\t%s\t%s\n' "$name" "$t0" "$t1" "$((t1 - t0))" >> "$RUN/stage_times.tsv"
}

stage download python scripts/download_data.py --config "${CFG[@]}" --output_dir "$RUN" "${SET[@]}"
stage baselines python scripts/run_baselines.py --config "${CFG[@]}" --output_dir "$RUN" "${SET[@]}"
stage neural python scripts/run_ablations.py --config "${CFG[@]}" --output_dir "$RUN" "${SET[@]}"
mkdir -p "$RUN/results"
stage evaluate python scripts/evaluate.py --config "${CFG[@]}" --output_dir "$RUN" --results_dir "$RUN/results" "${SET[@]}"
stage figures python scripts/make_figures.py --results_dir "$RUN/results" --assets_dir "$RUN/assets"

if [ "${SENSITIVITY:-1}" = "1" ] && [ "$CLUSTER" != "kmer" ]; then
  KRUN="$OUT/kmer"; mkdir -p "$KRUN/results"
  KSET=(--set "cluster.method=kmer" "${EXTRA[@]}")
  stage sens_download python scripts/download_data.py --config "${CFG[@]}" --output_dir "$KRUN" "${KSET[@]}"
  stage sens_baselines python scripts/run_baselines.py --config "${CFG[@]}" --output_dir "$KRUN" --skip_zero_shot "${KSET[@]}"
  stage sens_evaluate python scripts/evaluate.py --config "${CFG[@]}" --output_dir "$KRUN" --results_dir "$KRUN/results" "${KSET[@]}"
fi
cp "$RUN/stage_times.tsv" "$RUN/results/stage_times.tsv"
echo "ALL DONE. Copy $RUN/results and $RUN/assets back into the repo's results/ and assets/."
