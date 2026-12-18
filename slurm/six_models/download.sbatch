#!/bin/bash
#SBATCH --job-name=um-six-download
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=outputs/slurm/%x-%j.out

# CPU-only: download the new models' weights once, so the GPU jobs on several nodes don't all start the same first
# download (the shared cache's locks don't work across nodes). NEW_MODELS="a b" names them.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

uv run --no-sync python -m experiments.download_models --models $NEW_MODELS
