#!/bin/bash
# Six-model hub, step 1 (GPU): everything the two new models (configs/models_6.yaml, array tasks 4-5) need that the
# four P2 models already have: MMLU caches in every format, refusal responses, labels and caches, sycophancy responses,
# labels and caches, and the anchor-pool caches. Nothing is rerun for the four P2 models.
# Run from the repo root on the login node:  bash slurm/six_models/submit_data.sh
# Then, before slurm/six_models/submit_analysis.sh, read the label reports (um-e0-label-*.out, um-u0-syco-label-*.out),
# hand-label the uncertain responses and do the 50-label hand-checks for both new models, as for the other four.
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p outputs/slurm
export UM_MODELS=configs/models_6.yaml  # every job below reads it
source slurm/models.sh
NEW_TASKS=4-5
NEW="${MODELS[4]} ${MODELS[5]}"

download=$(NEW_MODELS="$NEW" sbatch --parsable slurm/six_models/download.sbatch)
gpu=(--parsable --array="$NEW_TASKS" --dependency=afterok:"$download")

mmlu=$(sbatch "${gpu[@]}" slurm/e1/cache_mmlu.sbatch)
# aftercorr: each model's extra formats start once its full-format cache (which holds the labels) exists
formats=$(sbatch --parsable --array="$NEW_TASKS" --dependency=aftercorr:"$mmlu" slurm/p2/cache_mmlu_formats.sbatch)
refusal_generate=$(sbatch "${gpu[@]}" slurm/e0_refusal/generate.sbatch)
refusal_label=$(LABEL_MODELS="$NEW" sbatch --parsable --dependency=afterok:"$refusal_generate" slurm/e0_refusal/label.sbatch)
refusal_cache=$(sbatch "${gpu[@]}" slurm/e0_refusal/cache.sbatch)
syco_generate=$(sbatch "${gpu[@]}" slurm/p2/generate_sycophancy.sbatch)
syco_label=$(LABEL_MODELS="$NEW" sbatch --parsable --dependency=afterok:"$syco_generate" slurm/p2/label_sycophancy.sbatch)
syco_cache=$(sbatch "${gpu[@]}" slurm/p2/cache_sycophancy.sbatch)
anchors=$(sbatch "${gpu[@]}" slurm/p2/cache_anchors.sbatch)

echo "new models: $NEW"
echo "submitted: download=$download  mmlu=$mmlu  mmlu formats=$formats"
echo "  refusal: generate=$refusal_generate  label=$refusal_label  cache=$refusal_cache"
echo "  sycophancy: generate=$syco_generate  label=$syco_label  cache=$syco_cache"
echo "  anchors=$anchors   (2 GPU tasks per array job)"
echo "follow with: squeue --me --format='%.18i %.22j %.8T %.10M %R'"
