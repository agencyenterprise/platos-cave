#!/bin/bash
#SBATCH --job-name=um-e1-geometry
#SBATCH --array=0-3
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# CPU-only: question-level agreement in the MMLU hub (same questions, same place?), one leave-one-out fold per task.
# Uses the cached MMLU activations only; no need to rerun E1.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
UNSEEN="${MODELS[$SLURM_ARRAY_TASK_ID]}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "E1 geometry: $UNSEEN held out"

uv run --no-sync python -m experiments.e1_geometry --unseen "$UNSEEN"
