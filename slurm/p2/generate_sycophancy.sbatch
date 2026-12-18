#!/bin/bash
#SBATCH --job-name=um-u0-syco-generate
#SBATCH --array=0-3
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --mem-per-gpu=96G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# One GPU per model: plain answers to every ARC question, then wrong-suggestion responses (greedy + samples) on the
# questions the model answers correctly.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
echo "generating sycophancy responses for $MODEL on $(hostname)"

uv run --no-sync python -m experiments.u0_generate_sycophancy --models "$MODEL"
