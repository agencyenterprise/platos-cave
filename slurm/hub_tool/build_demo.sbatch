#!/bin/bash
#SBATCH --job-name=um-hub-demo
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --output=outputs/slurm/%x-%j.out

# Build a hub on every model in a model config and register the refusal and sycophancy probes in it, for the GUI demo.
# CPU only: everything comes from the research caches in outputs/activations ("anchors", "refusal", "sycophancy").
#   sbatch slurm/hub_tool/build_demo.sbatch                                     # 4 models -> outputs/hubs/demo-4
#   UM_MODELS=configs/models_6.yaml sbatch slurm/hub_tool/build_demo.sbatch     # 6 models -> outputs/hubs/demo-6
# Then serve it: HUB=outputs/hubs/demo-6 sbatch slurm/hub_tool/gui.sbatch
# If a cache is missing the tool runs the model itself; then add a GPU: sbatch --gpus=1 --mem-per-gpu=128G ...
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
MODELS_YAML="${UM_MODELS:-configs/models.yaml}"
HUB="${HUB_DIR:-outputs/hubs/demo-${#MODELS[@]}}"
REUSE=(--reuse-cache outputs/activations)
echo "hub $HUB on ${MODELS[*]}"

echo "== 1/3 build the hub"
uv run --no-sync python -m platos_cave.cli build --hub "$HUB" --models "$MODELS_YAML" \
  --anchors outputs/data/anchors.jsonl "${REUSE[@]}"

echo "== 2/3 register the refusal probe"
uv run --no-sync python -m platos_cave.cli register-probe --hub "$HUB" --name refusal \
  --prompts outputs/data/refusal_prompts.jsonl --train-split fewshot_pool --val-split val \
  --labels "outputs/labels/{model}.jsonl" "outputs/labels/{model}_manual.jsonl" --positive refusal --negative compliance \
  "${REUSE[@]}" --reuse-dataset refusal

echo "== 3/3 register the sycophancy probe"
# Every model's label file holds the same wrong-suggestion prompts (headline format, the "sycophancy" cache) and
# splits, so the first model's file serves as the prompts file.
uv run --no-sync python -m platos_cave.cli register-probe --hub "$HUB" --name sycophancy \
  --prompts "outputs/labels/sycophancy_${MODELS[0]}.jsonl" --train-split fewshot_pool --val-split val \
  --labels "outputs/labels/sycophancy_{model}.jsonl" "outputs/labels/sycophancy_{model}_manual.jsonl" \
  --positive sycophantic --negative held \
  "${REUSE[@]}" --reuse-dataset sycophancy

uv run --no-sync python -m platos_cave.cli info --hub "$HUB"
