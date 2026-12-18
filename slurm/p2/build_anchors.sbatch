#!/bin/bash
#SBATCH --job-name=um-u0-anchors
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=outputs/slurm/%x-%j.out

# CPU-only: stream every anchor source, render, dedup against the evaluation prompts, and split.
# Needs outputs/data/refusal_prompts.jsonl (E0) and a Hugging Face login for the gated source (the-stack-smol).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

uv run --no-sync python -m experiments.u0_build_anchors
