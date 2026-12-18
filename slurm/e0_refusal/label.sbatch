#!/bin/bash
#SBATCH --job-name=um-e0-label
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --mem-per-gpu=64G
#SBATCH --output=outputs/slurm/%x-%j.out

# One GPU, all models in sequence: a single job so WildGuard is downloaded once rather than from several nodes at once.
# LABEL_MODELS="a b" labels only those models (default: every model in the model config).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

uv run --no-sync python -m experiments.e0_label_refusal ${LABEL_MODELS:+--models $LABEL_MODELS}
