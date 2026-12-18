#!/bin/bash
#SBATCH --job-name=um-e0-generate
#SBATCH --array=0-3
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --mem-per-gpu=96G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# One GPU per model: greedy responses to every refusal prompt, plus sampled responses on borderline prompts.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
echo "generating refusal-prompt responses for $MODEL on $(hostname)"

uv run --no-sync python -m experiments.e0_generate_refusal --models "$MODEL"
