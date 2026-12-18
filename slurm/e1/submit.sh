#!/bin/bash
# Submit the first experiment (E0 prompt build -> E0 MMLU caching -> E1) as a chain of dependent jobs.
# Run from the repo root on the login node:  bash slurm/e1/submit.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p outputs/slurm

prompts=$(sbatch --parsable slurm/e1/build_prompts.sbatch)
cache=$(sbatch --parsable --dependency=afterok:"$prompts" slurm/e1/cache_mmlu.sbatch)
space=$(sbatch --parsable --dependency=afterok:"$cache" slurm/e1/mmlu_space.sbatch)

echo "submitted: prompts=$prompts  mmlu-cache=$cache (4 GPU tasks)  e1=$space (4 CPU folds)"
echo "follow with: squeue --me   |   logs <jobid>   |   tail -f outputs/slurm/*.out"
