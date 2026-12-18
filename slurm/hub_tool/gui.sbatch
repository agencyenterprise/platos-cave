#!/bin/bash
#SBATCH --job-name=um-hub-gui
#SBATCH --gpus=1
#SBATCH --mem-per-gpu=128G
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output=outputs/slurm/%x-%j.out

# Serve the hub GUI (browse the hub, monitor a model with its probes, register probes) from a GPU node. Jobs in the
# GUI run one at a time on this job's GPU, one model loaded at a time.
# Once, on the login node: uv sync --extra gui
#   HUB=outputs/hubs/<name> sbatch slurm/hub_tool/gui.sbatch
#   HUB=hf:<org>/<name> PORT=7870 sbatch slurm/hub_tool/gui.sbatch
# Then follow the tunnel line printed at the top of outputs/slurm/um-hub-gui-<jobid>.out (needs the aes-login and
# compute-h200-177-* blocks in your ~/.ssh/config; see the cluster-access notes) and open http://localhost:$PORT.
# The GUI stops when the job does: scancel <jobid>. Monitor runs and staged probes stay in $RESULTS.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1

HUB="${HUB:?set HUB=outputs/hubs/<name> or hf:<org>/<name>}"
PORT="${PORT:-7860}"
RESULTS="${RESULTS:-outputs/gui}"

echo "GUI for hub $HUB on $(hostname):$PORT"
echo "On your laptop:  ssh -N -L $PORT:localhost:$PORT $(hostname)   then open http://localhost:$PORT"

uv run --no-sync python -m platos_cave.cli gui --hub "$HUB" --port "$PORT" --results-dir "$RESULTS" \
  --reuse-cache outputs/activations
