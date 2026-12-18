#!/bin/bash
#SBATCH --job-name=um-e1-space
#SBATCH --array=0-3
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# CPU-only: one leave-one-out fold per array task (PCA, Procrustes and sklearn probes on cached activations).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
UNSEEN="${MODELS[$SLURM_ARRAY_TASK_ID]}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "E1 fold: $UNSEEN held out"

uv run --no-sync python -m experiments.e1_mmlu_space --unseen "$UNSEEN" --output "e1_mmlu_space_${UNSEEN}.csv"
