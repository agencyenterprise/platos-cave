#!/bin/bash
#SBATCH --job-name=um-layer-curve
#SBATCH --array=0-3
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# CPU-only diagnostic: for one behavior, every unseen layer registered on the fold's headline universal hub, with the
# label-free alignment errors and the hub's transfer per layer. Needs that fold's headline run (U2 for refusal, U3b
# for sycophancy). BEHAVIOR=refusal|sycophancy:  BEHAVIOR=sycophancy sbatch slurm/p2/unseen_layer_curve.sbatch
# Six-model hub: UM_MODELS=configs/models_6.yaml BEHAVIOR=... sbatch --array=0-5 slurm/p2/unseen_layer_curve.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
UNSEEN="${MODELS[$SLURM_ARRAY_TASK_ID]}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "unseen-layer curve, $BEHAVIOR: $UNSEEN held out"

uv run --no-sync python -m experiments.unseen_layer_curve --behavior "$BEHAVIOR" --unseen "$UNSEEN"
