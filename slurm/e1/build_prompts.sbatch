#!/bin/bash
#SBATCH --job-name=um-e0-prompts
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=outputs/slurm/%x-%j.out

# CPU-only: sync the environment once (later jobs reuse it without syncing), then build the MMLU set and splits.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

uv sync --frozen
uv run --no-sync python -m experiments.e0_build_prompts --parts mmlu  # refusal prompts come later (gated datasets)
