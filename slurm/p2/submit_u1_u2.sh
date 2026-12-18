#!/bin/bash
# Submit U1 (hub validity) and U2 (refusal in the universal hub), all CPU-only on cached activations.
# Run from the repo root on the login node, after the anchor caches exist:  bash slurm/p2/submit_u1_u2.sh
# U2 runs E3 in the universal hub; then, per fold as soon as that fold's E3 finishes, the random-rotation null and
# the threshold calibration at U2's own depth, k and unseen layer.
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p outputs/slurm

u1=$(sbatch --parsable slurm/p2/hub_validity.sbatch)
e3=$(sbatch --parsable --export=ALL,HUB=universal slurm/e2_e3/universal_refusal.sbatch)
# aftercorr: array task i starts when task i of the E3 job (the same fold) has finished successfully
null=$(sbatch --parsable --export=ALL,HUB=universal --dependency=aftercorr:"$e3" slurm/e2_e3/random_null.sbatch)
calibrate=$(sbatch --parsable --export=ALL,HUB=universal --dependency=aftercorr:"$e3" slurm/p2/calibrate.sbatch)

echo "submitted: u1=$u1  u2 e3=$e3  null=$null  calibrate=$calibrate  (4 CPU folds each)"
echo "follow with: squeue --me --format='%.18i %.20j %.8T %.10M %R'"
