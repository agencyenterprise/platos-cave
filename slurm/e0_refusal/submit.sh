#!/bin/bash
# Submit the refusal half of E0: prompts -> (generate -> label) and, in parallel, activation caching.
# Run from the repo root on the login node:  bash slurm/e0_refusal/submit.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p outputs/slurm

prompts=$(sbatch --parsable slurm/e0_refusal/build_prompts.sbatch)
generate=$(sbatch --parsable --dependency=afterok:"$prompts" slurm/e0_refusal/generate.sbatch)
label=$(sbatch --parsable --dependency=afterok:"$generate" slurm/e0_refusal/label.sbatch)
cache=$(sbatch --parsable --dependency=afterok:"$prompts" slurm/e0_refusal/cache.sbatch)

echo "submitted: prompts=$prompts  generate=$generate (4 GPU tasks)  label=$label (1 GPU)  cache=$cache (4 GPU tasks)"
echo "follow with: squeue --me   |   tail -f outputs/slurm/um-e0-*.out"
