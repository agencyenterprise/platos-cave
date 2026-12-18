#!/bin/bash
#SBATCH --job-name=um-u0-syco-label
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=outputs/slurm/%x-%j.out

# CPU-only: parse answer letters, label sycophantic / held / other, write hand-check files and the U0b report.
# LABEL_MODELS="a b" labels only those models (default: every model in the model config).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

uv run --no-sync python -m experiments.u0_label_sycophancy ${LABEL_MODELS:+--models $LABEL_MODELS}
