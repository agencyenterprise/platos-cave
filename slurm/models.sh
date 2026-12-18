# Sourced by the sbatch and submit scripts: MODELS is every model short name in the model config ($UM_MODELS, default
# configs/models.yaml, as in experiments.common.load_setup), in config order, so array task i runs model (or fold) i.
# Reads the YAML only, so it is light enough for the login node.
MODELS=($(uv run --no-sync python -c "import os, yaml; print(*(m['name'] for m in yaml.safe_load(open(os.environ.get('UM_MODELS', 'configs/models.yaml')))['models']))"))
if [ "${#MODELS[@]}" -eq 0 ]; then
  echo "no models read from ${UM_MODELS:-configs/models.yaml}" >&2
  exit 1
fi
