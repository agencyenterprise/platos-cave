#!/bin/bash
#SBATCH --job-name=um-hub-tool-mmlu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --output=outputs/slurm/%x-%j.out

# Register an MMLU subject probe (STEM = 1 vs. humanities = 0) in an existing hub and test it on the unseen model,
# reusing the research MMLU caches (CPU only). Run slurm/hub_tool/test.sbatch first: it builds the hub.
# FORMAT=no_instruction (default): question and options, without the closing "Answer with the letter..." instruction.
# FORMAT=question: the question sentence alone.  FORMAT=full: everything.
#   sbatch slurm/hub_tool/mmlu_subject.sbatch
#   FORMAT=question UNSEEN=qwen3-32b sbatch slurm/hub_tool/mmlu_subject.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # flush prints to the log immediately
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

FORMAT="${FORMAT:-no_instruction}"
UNSEEN="${UNSEEN:-gemma-3-12b}"
HUB="${HUB_DIR:-outputs/hubs/test-$UNSEEN}"
PROMPTS="outputs/data/mmlu_stem_$FORMAT.jsonl"
CACHE="mmlu"; [ "$FORMAT" != full ] && CACHE="mmlu_$FORMAT"  # research cache name for this format
PROBE="mmlu_stem_$FORMAT"
REUSE=(--reuse-cache outputs/activations --reuse-dataset "$CACHE")
echo "hub $HUB: probe $PROBE, tested on $UNSEEN"

echo "== 1/3 write the probe prompts"
uv run --no-sync python -m experiments.export_mmlu_probe --format "$FORMAT"

echo "== 2/3 register the probe on the seen models (train: anchor split, val: val split)"
uv run --no-sync python -m platos_cave.cli register-probe --hub "$HUB" --name "$PROBE" --prompts "$PROMPTS" \
  --train-split anchor --val-split val "${REUSE[@]}"

echo "== 3/3 evaluate it on the unseen model's test questions"
uv run --no-sync python -m platos_cave.cli evaluate --hub "$HUB" --model "$UNSEEN" --probes "$PROBE" \
  --prompts "$PROMPTS" --split test "${REUSE[@]}" \
  --scores "$HUB/scores_${PROBE}_$UNSEEN.jsonl" --summary "$HUB/summary_${PROBE}_$UNSEEN.jsonl"

uv run --no-sync python -m platos_cave.cli info --hub "$HUB"
