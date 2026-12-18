#!/bin/bash
# Submit U4's anchor-count and seen-model-count sweeps for every monitor (refusal, sycophancy, MMLU and the hub
# checks), CPU-only, one job per (sweep, monitor) with one array task per fold.
# Run from the repo root on the login node, after U2 and U3b in the universal hub:  bash slurm/p2/submit_u4.sh
# Six-model hub:  UM_MODELS=configs/models_6.yaml bash slurm/p2/submit_u4.sh
# To wait for running U2/U3b jobs:  AFTER=<jobid>[:<jobid>] bash slurm/p2/submit_u4.sh
# One sweep only:  SWEEPS=anchors bash slurm/p2/submit_u4.sh  (default: anchors models)
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p outputs/slurm
source slurm/models.sh
folds="0-$((${#MODELS[@]} - 1))"

dep=()
if [[ -n "${AFTER:-}" ]]; then dep=(--dependency=afterok:"$AFTER"); fi

for sweep in ${SWEEPS:-anchors models}; do
  for monitor in refusal sycophancy hub; do
    job=$(sbatch --parsable --array="$folds" ${dep[@]+"${dep[@]}"} --export=ALL,SWEEP=$sweep,MONITOR=$monitor slurm/p2/u4_sweep.sbatch)
    echo "submitted: $sweep sweep, $monitor monitor = $job (${#MODELS[@]} CPU folds)"
  done
done
echo "follow with: squeue --me --format='%.18i %.20j %.8T %.10M %R'"
