#!/bin/bash
# Submit U3, all CPU-only on cached activations: U3a (native, per model) and U3b (transfer, per fold) in both hubs;
# then, per fold as soon as that fold's U3b finishes, the random-rotation null and the direction thresholds.
# Run from the repo root on the login node:  bash slurm/p2/submit_u3.sh
# U3b does not wait for U3a; read the U3a gate (python -m experiments.u3a_native_sycophancy --gate) before U3b.
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p outputs/slurm

u3a=$(sbatch --parsable slurm/p2/u3a_native.sbatch)
echo "submitted: u3a=$u3a"
for hub in universal mmlu; do
  u3b=$(sbatch --parsable --export=ALL,HUB=$hub slurm/p2/u3b_transfer.sbatch)
  # aftercorr: array task i starts when task i of the U3b job (the same fold) has finished successfully
  null=$(sbatch --parsable --export=ALL,HUB=$hub,BEHAVIOR=sycophancy --dependency=aftercorr:"$u3b" slurm/e2_e3/random_null.sbatch)
  calibrate=$(sbatch --parsable --export=ALL,HUB=$hub,BEHAVIOR=sycophancy --dependency=aftercorr:"$u3b" slurm/p2/calibrate.sbatch)
  echo "submitted ($hub hub): u3b=$u3b  null=$null  calibrate=$calibrate  (4 CPU folds each)"
done
echo "follow with: squeue --me --format='%.18i %.20j %.8T %.10M %R'"
