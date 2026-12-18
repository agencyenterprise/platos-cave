#!/bin/bash
#SBATCH --job-name=um-e3-null
#SBATCH --array=0-3
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# CPU-only: random-rotation null for E3's random-map control, one fold per array task.
# Needs that fold's E3 CSV for the same hub (it reuses the depth, k and layer E3 chose). HUB=mmlu (default) or universal.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
UNSEEN="${MODELS[$SLURM_ARRAY_TASK_ID]}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
HUB="${HUB:-mmlu}"
BEHAVIOR="${BEHAVIOR:-refusal}"  # BEHAVIOR=sycophancy reads U3b's results and configs/u3.yaml
CONFIG=$([ "$BEHAVIOR" = refusal ] && echo configs/e3.yaml || echo configs/u3.yaml)
echo "E3 random null in the $HUB hub: $UNSEEN held out"

uv run --no-sync python -m experiments.e3_random_null --hub "$HUB" --behavior "$BEHAVIOR" --config "$CONFIG" --unseen "$UNSEEN"
