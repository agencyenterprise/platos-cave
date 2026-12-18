#!/bin/bash
#SBATCH --job-name=um-u3a-gate
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=outputs/slurm/%x-%j.out

# CPU-only: the U3a gate over every model's native sycophancy results (writes u3a_gate.csv). Run after U3a.
# GATE_MODELS sets how many models must pass (default 3, the plan's 3 of 4):  GATE_MODELS=5 sbatch slurm/p2/u3a_gate.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

uv run --no-sync python -m experiments.u3a_native_sycophancy --gate --gate-models "${GATE_MODELS:-3}"
