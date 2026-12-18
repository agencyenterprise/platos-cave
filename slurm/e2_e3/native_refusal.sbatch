#!/bin/bash
#SBATCH --job-name=um-e2-native
#SBATCH --array=0-3
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# CPU-only: native refusal ceiling, few-shot native probes and the input-confound check, one model per array task.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "E2: native refusal probes for $MODEL"

uv run --no-sync python -m experiments.e2_native_refusal --models "$MODEL" --output "e2_native_refusal_${MODEL}.csv"
