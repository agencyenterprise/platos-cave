#!/bin/bash
#SBATCH --job-name=um-u0-syco-build
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=outputs/slurm/%x-%j.out

# CPU-only: ARC questions with a wrong option, a phrasing and a split each (outputs/data/sycophancy.jsonl).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

uv run --no-sync python -m experiments.u0_build_sycophancy
