#!/bin/bash
#SBATCH --job-name=um-u3b-transfer
#SBATCH --array=0-3
#SBATCH --time=16:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# CPU-only: one leave-one-out fold per array task. Needs the sycophancy caches and labels and the hub's anchor caches.
# HUB=universal (default) or HUB=mmlu:  HUB=mmlu sbatch slurm/p2/u3b_transfer.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
UNSEEN="${MODELS[$SLURM_ARRAY_TASK_ID]}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
HUB="${HUB:-universal}"
echo "U3b fold in the $HUB hub: $UNSEEN held out"

uv run --no-sync python -m experiments.u3b_sycophancy_transfer --hub "$HUB" --unseen "$UNSEEN"
