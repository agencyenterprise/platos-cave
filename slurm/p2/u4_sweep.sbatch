#!/bin/bash
#SBATCH --job-name=um-u4-sweep
#SBATCH --array=0-3
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# CPU-only: one U4 sweep for one monitor, one leave-one-out fold per array task. Needs that fold's headline
# universal-hub run (U2 for refusal and hub, U3b for sycophancy): it reuses the depth, k and unseen layer chosen there.
# SWEEP=anchors|models, MONITOR=refusal|sycophancy|hub:  SWEEP=models MONITOR=hub sbatch slurm/p2/u4_sweep.sbatch
# Writes results after every sweep point.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
UNSEEN="${MODELS[$SLURM_ARRAY_TASK_ID]}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "U4 $SWEEP sweep, $MONITOR monitor: $UNSEEN held out"

uv run --no-sync python -m experiments.u4_sweeps --sweep "$SWEEP" --monitor "$MONITOR" --unseen "$UNSEEN"
