#!/bin/bash
#SBATCH --job-name=um-e0-refusal-cache
#SBATCH --array=0-3
#SBATCH --gpus=1
#SBATCH --time=01:30:00
#SBATCH --mem-per-gpu=96G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# One GPU per model: last-prompt-token states for every refusal prompt, plain and under the two personas.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
echo "caching refusal activations for $MODEL on $(hostname)"

uv run --no-sync python -m experiments.e0_cache_refusal --models "$MODEL"
