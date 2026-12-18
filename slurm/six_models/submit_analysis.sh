#!/bin/bash
# Six-model hub, step 2 (CPU): rerun the universal-hub results with all six models, one leave-one-out fold per array
# task: U1 (tag probes, MMLU probes, geometry), E2 and U3a (native refusal and sycophancy, per model), U2 (refusal
# transfer) and U3b (sycophancy transfer), each followed per fold by its random-rotation null and direction
# thresholds; then U4's anchor-count and seen-model-count sweeps. Results go to outputs/results/six_models/.
# Run from the repo root on the login node, after slurm/six_models/submit_data.sh and the hand-checks:
#   bash slurm/six_models/submit_analysis.sh
# The U3a gate runs as soon as U3a finishes, at >= 5 of 6 models passing (the plan's 3 of 4 was set for four models);
# its verdict is at the end of um-u3a-gate-<jobid>.out. GATE_MODELS=<n> bash slurm/six_models/submit_analysis.sh changes it.
# Five seen models per fold instead of three, so the jobs get more time and memory than the four-model ones.
# The unseen layer is searched over every layer (configs/e3.yaml, configs/u3.yaml: unseen_window 1.0, set 2026-12-10
# before any six-model transfer result). Each transfer fold is followed by the unseen-layer curve, which also scores
# the pre-set d* ± 0.05 rule for comparison.
# Transfer chain only (U2, U3b, nulls, calibrations, curves, U4), e.g. after cancelling it to change the layer rule:
#   STEPS=transfer bash slurm/six_models/submit_analysis.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p outputs/slurm
export UM_MODELS=configs/models_6.yaml  # every job below reads it
source slurm/models.sh
ALL="0-$((${#MODELS[@]} - 1))"
GATE_MODELS="${GATE_MODELS:-5}"  # models that must pass the U3a gate, of 6
big=(--parsable --array="$ALL" --time=48:00:00 --mem=192G)

STEPS="${STEPS:-all}"  # all, or transfer
if [[ "$STEPS" == all ]]; then
  u1=$(sbatch "${big[@]}" --export=ALL,HUB=universal slurm/p2/hub_validity.sbatch)
  e2=$(sbatch --parsable --array="$ALL" slurm/e2_e3/native_refusal.sbatch)
  u3a=$(sbatch --parsable --array="$ALL" slurm/p2/u3a_native.sbatch)
  gate=$(sbatch --parsable --export=ALL,GATE_MODELS="$GATE_MODELS" --dependency=afterok:"$u3a" slurm/p2/u3a_gate.sbatch)
  echo "submitted: u1=$u1  e2=$e2  u3a=$u3a  u3a gate=$gate (needs $GATE_MODELS of ${#MODELS[@]})"
elif [[ "$STEPS" != transfer ]]; then
  echo "STEPS must be all or transfer" >&2
  exit 1
fi

transfer=()
for behavior in refusal sycophancy; do
  script=$([ "$behavior" = refusal ] && echo slurm/e2_e3/universal_refusal.sbatch || echo slurm/p2/u3b_transfer.sbatch)
  run=$(sbatch "${big[@]}" --export=ALL,HUB=universal "$script")
  # aftercorr: array task i starts when task i of the transfer job (the same fold) has finished successfully
  after=(--parsable --array="$ALL" --time=12:00:00 --mem=160G --export=ALL,HUB=universal,BEHAVIOR=$behavior --dependency=aftercorr:"$run")
  null=$(sbatch "${after[@]}" slurm/e2_e3/random_null.sbatch)
  calibrate=$(sbatch "${after[@]}" slurm/p2/calibrate.sbatch)
  curve=$(sbatch --parsable --array="$ALL" --time=04:00:00 --export=ALL,BEHAVIOR=$behavior --dependency=aftercorr:"$run" slurm/p2/unseen_layer_curve.sbatch)
  echo "submitted ($behavior): transfer=$run  null=$null  calibrate=$calibrate  curve=$curve"
  transfer+=("$run")
done

AFTER="${transfer[0]}:${transfer[1]}" bash slurm/p2/submit_u4.sh
echo "follow with: squeue --me --format='%.18i %.22j %.8T %.10M %R'"
