#!/bin/bash
# Submit U0a: build the anchor pool (CPU), then cache it for all four models (GPU).
# Run from the repo root on the login node:  bash slurm/p2/submit_anchors.sh
# Check the build log (coverage and dedup counts) before the cache jobs start, or cancel them.
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p outputs/slurm

build=$(sbatch --parsable slurm/p2/build_anchors.sbatch)
cache=$(sbatch --parsable --dependency=afterok:"$build" slurm/p2/cache_anchors.sbatch)

echo "submitted: build=$build (CPU)  cache=$cache (4 GPU tasks)"
echo "follow with: squeue --me   |   tail -f outputs/slurm/um-u0-anchors-$build.out"
