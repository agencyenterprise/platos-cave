#!/bin/bash
#SBATCH --job-name=um-p2-calibrate
#SBATCH --array=0-3
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=outputs/slurm/%x-%A_%a.out

# CPU-only: the direction thresholds, measured inside one hub. One fold per array task.
# HUB=mmlu (default) or HUB=universal (needs the anchor caches):  HUB=universal sbatch slurm/p2/calibrate.sbatch
# Uses the depth, k and layer chosen by this hub's own E3 run (U2) when it exists, else by the MMLU hub's E3,
# else depth 0.9 and k 1024. The log says which.
# DEPTHS="0.3 0.5 0.7" also calibrates at those depths (writes calibrate_thresholds[_<hub>]_depths_<model>.csv).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
UNSEEN="${MODELS[$SLURM_ARRAY_TASK_ID]}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
HUB="${HUB:-mmlu}"
BEHAVIOR="${BEHAVIOR:-refusal}"  # BEHAVIOR=sycophancy reads U3b's results and configs/u3.yaml
CONFIG=$([ "$BEHAVIOR" = refusal ] && echo configs/e3.yaml || echo configs/u3.yaml)
echo "threshold calibration in the $HUB hub: $UNSEEN held out"

uv run --no-sync python -m experiments.calibrate_thresholds --hub "$HUB" --behavior "$BEHAVIOR" --config "$CONFIG" --unseen "$UNSEEN" ${DEPTHS:+--depths $DEPTHS}
