#!/bin/bash
# Cache the two extra MMLU prompt formats (GPU), then rerun U1 in the universal hub and run it in the MMLU hub (CPU).
# Run from the repo root on the login node:  bash slurm/p2/submit_mmlu_formats.sh
# If an earlier U1 job is still running, pass its id so the rerun (which rewrites the same files) waits for it:
#   U1_JOB=<jobid> bash slurm/p2/submit_mmlu_formats.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p outputs/slurm

cache=$(sbatch --parsable slurm/p2/cache_mmlu_formats.sbatch)
after="afterok:$cache${U1_JOB:+,afterany:$U1_JOB}"
universal=$(sbatch --parsable --export=ALL,HUB=universal --dependency="$after" slurm/p2/hub_validity.sbatch)
mmlu=$(sbatch --parsable --export=ALL,HUB=mmlu --dependency=afterok:"$cache" slurm/p2/hub_validity.sbatch)

echo "submitted: cache=$cache (4 GPU)  u1 universal=$universal  u1 mmlu hub=$mmlu (4 CPU folds each)"
echo "follow with: squeue --me --format='%.18i %.22j %.8T %.10M %R'"
