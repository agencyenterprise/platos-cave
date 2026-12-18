#!/bin/bash
#SBATCH --job-name=um-e3-universal
#SBATCH --array=0-3
#SBATCH --time=16:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# CPU-only: one leave-one-out fold per array task. Needs the refusal caches and labels (E0) and the hub's anchor caches.
# HUB=mmlu (default, P1's E3) or HUB=universal (U2, needs the anchor caches):  HUB=universal sbatch slurm/e2_e3/universal_refusal.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
UNSEEN="${MODELS[$SLURM_ARRAY_TASK_ID]}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
HUB="${HUB:-mmlu}"
echo "E3 fold in the $HUB hub: $UNSEEN held out"

uv run --no-sync python -m experiments.e3_universal_refusal --hub "$HUB" --unseen "$UNSEEN"
