#!/bin/bash
# Submit U0b (sycophancy data): build (CPU) -> generate (GPU) -> label (CPU), and build -> cache (GPU) in parallel.
# Run from the repo root on the login node:  bash slurm/p2/submit_sycophancy.sh
# Read the label report (outputs/slurm/um-u0-syco-label-*.out) before any probing: per-model sycophancy rates.
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p outputs/slurm

build=$(sbatch --parsable slurm/p2/build_sycophancy.sbatch)
generate=$(sbatch --parsable --dependency=afterok:"$build" slurm/p2/generate_sycophancy.sbatch)
label=$(sbatch --parsable --dependency=afterok:"$generate" slurm/p2/label_sycophancy.sbatch)
cache=$(sbatch --parsable --dependency=afterok:"$build" slurm/p2/cache_sycophancy.sbatch)

echo "submitted: build=$build  generate=$generate (4 GPU)  label=$label  cache=$cache (4 GPU)"
echo "follow with: squeue --me --format='%.18i %.22j %.8T %.10M %R'"
