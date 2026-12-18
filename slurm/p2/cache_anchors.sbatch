#!/bin/bash
#SBATCH --job-name=um-u0-cache
#SBATCH --array=0-3
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --mem-per-gpu=96G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# One GPU per model: last-prompt-token states for every anchor-pool prompt.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
echo "caching anchor-pool activations for $MODEL on $(hostname)"

uv run --no-sync python -m experiments.u0_cache_anchors --models "$MODEL"
