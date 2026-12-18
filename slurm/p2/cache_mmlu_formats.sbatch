#!/bin/bash
#SBATCH --job-name=um-u1-mmlu-formats
#SBATCH --array=0-3
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --mem-per-gpu=96G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# One GPU per model: MMLU activations in the two extra prompt formats U1 compares (no closing instruction; the
# question sentence alone). Reuses each model's full-format labels, so the full-format MMLU cache must exist.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
echo "caching extra MMLU formats for $MODEL on $(hostname)"

uv run --no-sync python -m experiments.e0_cache_mmlu --models "$MODEL" --formats no_instruction question
