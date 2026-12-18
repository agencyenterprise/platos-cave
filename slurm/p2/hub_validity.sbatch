#!/bin/bash
#SBATCH --job-name=um-u1-validity
#SBATCH --array=0-3
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# CPU-only: U1 hub validity (tag probes, MMLU probes, prompt geometry), one leave-one-out fold per array task.
# Needs the anchor caches (U0a), the MMLU caches in every format of configs/u1.yaml (slurm/p2/cache_mmlu_formats.sbatch)
# and the refusal caches (E0). Writes results after every depth.
# HUB=universal (default, U1) or HUB=mmlu (the same MMLU-format comparison in the MMLU hub, no tag probes).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
UNSEEN="${MODELS[$SLURM_ARRAY_TASK_ID]}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
HUB="${HUB:-universal}"
echo "U1 fold in the $HUB hub: $UNSEEN held out"

uv run --no-sync python -m experiments.u1_hub_validity --hub "$HUB" --unseen "$UNSEEN"
