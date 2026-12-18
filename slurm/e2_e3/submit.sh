#!/bin/bash
# Submit E2 (native refusal, per model) and E3 (universal refusal, per fold). Both are CPU-only on cached activations.
# Run from the repo root on the login node, after E0 refusal has finished and the labels are hand-checked:
#   bash slurm/e2_e3/submit.sh
# To chain behind a running E0 job instead:  AFTER=<jobid>[:<jobid>] bash slurm/e2_e3/submit.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p outputs/slurm

dep=()
if [[ -n "${AFTER:-}" ]]; then dep=(--dependency=afterok:"$AFTER"); fi

e2=$(sbatch --parsable ${dep[@]+"${dep[@]}"} slurm/e2_e3/native_refusal.sbatch)
e3=$(sbatch --parsable ${dep[@]+"${dep[@]}"} slurm/e2_e3/universal_refusal.sbatch)

echo "submitted: e2=$e2 (4 CPU tasks, one per model)  e3=$e3 (4 CPU folds)"
echo "follow with: squeue --me   |   tail -f outputs/slurm/um-e2-*.out outputs/slurm/um-e3-*.out"
