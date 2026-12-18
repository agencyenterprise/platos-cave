#!/bin/bash
#SBATCH --job-name=um-u3a-native
#SBATCH --array=0-3
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# CPU-only: native sycophancy ceiling, few-shot curve and confound checks, one model per array task.
# Needs the sycophancy caches and labels (U0b). Then apply the gate on all four:
#   uv run python -m experiments.u3a_native_sycophancy --gate
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "U3a: native sycophancy probes for $MODEL"

uv run --no-sync python -m experiments.u3a_native_sycophancy --models "$MODEL"
