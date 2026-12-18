#!/bin/bash
#SBATCH --job-name=um-e3-select
#SBATCH --array=0-3
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# CPU-only: rerun just E3's depth/k selection and write the full grid (e3_selection_*.csv), one fold per array task.
# Safe to run alongside E3; if that fold's E3 CSV exists, it checks the chosen depth and k match. HUB=mmlu or universal.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
UNSEEN="${MODELS[$SLURM_ARRAY_TASK_ID]}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
HUB="${HUB:-mmlu}"
echo "E3 selection grid in the $HUB hub: $UNSEEN held out"

uv run --no-sync python -m experiments.e3_selection --hub "$HUB" --unseen "$UNSEEN"
