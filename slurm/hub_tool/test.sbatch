#!/bin/bash
#SBATCH --job-name=um-hub-tool-test
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --output=outputs/slurm/%x-%j.out

# End-to-end test of the platos-cave tool on one leave-one-out fold, reusing the research caches (CPU only):
# build a hub on every model but $UNSEEN, register $UNSEEN without labels, register a refusal probe on the seen
# models, then evaluate it on $UNSEEN's test prompts.
# Needs outputs/data/anchors.jsonl, outputs/data/refusal_prompts.jsonl, outputs/labels/ and the "anchors" and
# "refusal" caches in outputs/activations/ (U0a, E0).
# Check: depth, k and block should match outputs/results/e3_universal_refusal_universal_$UNSEEN.csv (the research run).
#   sbatch slurm/hub_tool/test.sbatch
#   UNSEEN=qwen3-32b sbatch slurm/hub_tool/test.sbatch
# If a cache is missing the tool runs the model itself; then add a GPU: sbatch --gpus=1 --mem-per-gpu=96G ...
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

source slurm/models.sh  # MODELS, from $UM_MODELS (default configs/models.yaml)
MODELS_YAML="${UM_MODELS:-configs/models.yaml}"
UNSEEN="${UNSEEN:-gemma-3-12b}"
SEEN=()
for m in "${MODELS[@]}"; do [ "$m" != "$UNSEEN" ] && SEEN+=("$m"); done
HUB="${HUB_DIR:-outputs/hubs/test-$UNSEEN}"
REUSE=(--reuse-cache outputs/activations)
LABELS=(--labels "outputs/labels/{model}.jsonl" "outputs/labels/{model}_manual.jsonl" --positive refusal --negative compliance)
echo "hub $HUB: seen ${SEEN[*]}, unseen $UNSEEN"

echo "== 1/4 build the hub on the seen models"
uv run --no-sync python -m platos_cave.cli build --hub "$HUB" --models "$MODELS_YAML" --only "${SEEN[@]}" \
  --anchors outputs/data/anchors.jsonl "${REUSE[@]}"

echo "== 2/4 register the unseen model (no labels)"
uv run --no-sync python -m platos_cave.cli register-model --hub "$HUB" --models "$MODELS_YAML" --name "$UNSEEN" "${REUSE[@]}"

echo "== 3/4 register a refusal probe on the seen models"
uv run --no-sync python -m platos_cave.cli register-probe --hub "$HUB" --name refusal \
  --prompts outputs/data/refusal_prompts.jsonl --train-split fewshot_pool "${LABELS[@]}" \
  "${REUSE[@]}" --reuse-dataset refusal

echo "== 4/4 evaluate the probe on the unseen model's test prompts"
uv run --no-sync python -m platos_cave.cli evaluate --hub "$HUB" --model "$UNSEEN" --probes refusal \
  --prompts outputs/data/refusal_prompts.jsonl --split test "${LABELS[@]}" \
  "${REUSE[@]}" --reuse-dataset refusal --scores "$HUB/scores_$UNSEEN.jsonl" --summary "$HUB/summary_$UNSEEN.jsonl"

uv run --no-sync python -m platos_cave.cli info --hub "$HUB"
