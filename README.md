# Plato's Cave: A Universal Monitoring Hub
**Authors:** Emma Rafkin, Emma Krentz, Tom Taylor ([AE Studio](https://ae.studio))

**Write-up:** [LessWrong post](<LESSWRONG_POST_URL>). It is the most up-to-date description of the method and results.

**Status:** This started as a research project at the AI Alignment Hackathon in Brazil (see [Acknowledgments](#acknowledgments)). The code is shared as is, to reproduce the post and as a starting point for building your own Cave. <STATUS: e.g. "We plan to maintain it and welcome issues and PRs" / "It is not actively maintained">

The platonic representation hypothesis for universal monitoring. We create `Plato's Cave` universal activation hub where we can register behavioral probes. We then can learn how to map an unseen model's activations into the Cave *without labels* and use the universal probe to detect the behavior in the unseen model.

## Idea
The [platonic representation hypothesis](https://arxiv.org/pdf/2405.07987) posits that model spaces are converging. Cross-model transferability has been shown to be [possible across models of different sizes](https://aclanthology.org/2025.acl-long.185/), and [Plato's key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) showed that it can be done via a cheap rotation. 

Can we find a universal representation space, register probes for misaligned concepts in that space, and then use those probes to monitor unseen models?

![universal probes explainer](./assets/up.gif)


## Utility
- Doesn't require labeled data for the unseen model (or for the seen models, only for the probe creation)
- Probes can be finicky because they involve training a lot of parameters on usually sparse data. If a Cave is created from N models, we have `N x ||probe training data||` data to train the probe on. 
- As long as you can learn the rotation (cheap, requires relatively few activations), then you can use any preregistered probe that is in the Cave!
- It's really cool!

## How it works
### Hub creation
Given `N` seen models, we retrieve activations for the same "anchor" prompts. The goal is to map a space where the anchor prompts between models are as close as possible. We project them into each model's top `k` principal components via `PCA`. Then we fit a procrustes rotation + a global scale for a given layer (chosen based on relative depth) for models `M_1...M_N` to model `M_1` (therefore `M_1` to `M_1` is just an identity for the first pass). We then average those representations to approximate a Cave and rescale the new mean to the old mean's norm (averaging rotated copies shrinks the mean each round; without this the Cave collapses and never converges). We then repeat this process, fitting all of the models this time `M_1....M_N` against the Cave. We stop when the relative change in the average (‖new − old‖ / ‖old‖) is smaller than a threshold, or when we run this fitting process `50` times. We then do a final refit, fitting each model's map into the Cave.

We create Caves over `d` depths (models have different number of layers, so we look at relative depths) and `k` principal components. For each leave-one-out model, we choose the Cave where the probe has the best pooled validation AUROC for the seen models on a specific fixed probe type (the `selection_probe`).

### Unseen model registration and Probe creation
We train a probe for all possible Caves, and measure their success as AUROC on a held out validation split. We choose the best `d` and `k` based on this. 

For the unseen model, for **every cached layer** (default is every 2 layers) we fit a Procrustes map using the anchor fit prompts at that layer, and run an evaluation with 1000 held out anchor validation prompts. We score relative distance between the unseen model's projection of those prompts and the seen models' projections at their chosen layers. The layer with the smallest distance wins. The idea here is that while the anchor prompts might map better onto a layer, we are looking for the layer that best fits the layer that optimally represents the behavior we are trying to measure. In order to test the probe we map the unseen model's activations into the Cave and score it against the universal probe, the evaluation is leave-one-out.

We test probes from MMLU, sycophancy, and refusal datasets.

## To run
No pre-built Cave is published yet, so start by building your own (below) and pass its folder as `--hub`. Once a Cave is shared on Hugging Face, anyone can use it with `--hub hf:<org>/<Cave>` instead.

### Install
Clone the repo to build a Cave or use the GUI: `anchors` reads `configs/anchors.yaml` from the repo root, and the GUI needs the `gui` extra (`gradio`, `plotly`), which a plain pip install leaves out.
```bash
git clone https://github.com/agencyenterprise/platos-cave.git
cd platos-cave
uv sync --extra gui        # or: pip install -e ".[gui]"
```
To only run an existing Cave's probes, a pip install is enough:
```bash
pip install git+https://github.com/agencyenterprise/platos-cave.git
```

### Build and share a Cave
This needs a GPU pass over every model that fits the Cave, plus labeled prompts for each probe.
```bash
# 1. Anchor prompts (CPU). --exclude: eval prompts the anchors must not overlap
platos-cave anchors --output anchors.jsonl --exclude my_eval.jsonl
# 2. Fit the Cave on a list of models (a YAML like configs/models.yaml)
platos-cave build --hub hubs/my_hub --models configs/models.yaml --anchors anchors.jsonl
# 3. Train a probe from the Cave models' labels (labels/<model>.jsonl rows: {"id", "label"})
platos-cave register-probe --hub hubs/my_hub --name refusal --prompts prompts.jsonl --labels "labels/{model}.jsonl"
# 4. Share it (private repo unless --public); users then pass --hub hf:<org>/<Cave>
platos-cave push --hub hubs/my_hub --repo <org>/<Cave>
```
- **Prompts for a probe** can carry `"split"` (`train`/`val`; rows without one are split 80/20). A `"label"` in the prompts file applies to every model. Labels that differ by model, like behavior labels, go in per-model files instead.
- **String labels** are mapped with `--positive refusal --negative compliance`; any other value is dropped.
- **To skip running models** whose activations are already cached, add `--reuse-cache outputs/activations` to any command.
- **A Cave is plain JSON and tensors**, so it is safe to share. Its `cache/` folder holds activations; it is never pushed and can be deleted.
- **`register-probe` also estimates transfer** when two or more models have labels. Each model is left out in turn: the probe is trained on the others (depth and k included) and scored on the left-out model's val prompts. `info` shows the result. It is optimistic, because the left-out model still helped fit the Cave.

#### A small anchor set for a quick first run
The full pool in `configs/anchors.yaml` is 11,000 prompts from about 50 datasets, which takes a while to download and cache. For a first run, copy the config, lower `pool.total`, and pick a few sources with `--sources` (names from the config's `sources:` list):
```bash
cp configs/anchors.yaml configs/anchors_small.yaml   # then set pool.total: 1100 (1000 fit + 100 val anchors)
platos-cave anchors --config configs/anchors_small.yaml --output anchors_small.jsonl \
  --sources dolly no_robots nq_open gsm8k squad_v2 cnn_dailymail imdb wikipedia
platos-cave build --hub hubs/small_hub --models configs/models.yaml --anchors anchors_small.jsonl \
  --n-anchors 1000 --ks 128 256 --depths 0.5 0.7 0.9
```
A small Cave lines up less well than the full one, so treat its numbers as a smoke test.

### Run a Cave's probes on your model
You need a GPU that fits your model. You don't need labels, and you don't build anything.
```bash
platos-cave evaluate --hub hubs/my_hub --hf-id microsoft/phi-4 --prompts my_prompts.jsonl --scores scores.jsonl
```
- **`--hub`** takes a local Cave folder (like `hubs/my_hub` from the steps above) or a Cave on the Hugging Face Hub as `hf:<org>/<Cave>`.
- **`my_prompts.jsonl`:** one prompt per line, as `{"id": "1", "text": "..."}`. For a chat, use `"messages": [...]` instead of `"text"`.
- **The first run with a new model** downloads the Cave to `hubs/<Cave>/` and maps your model into it, using the Cave's own unlabeled anchor prompts. It prints an *alignment error* for your model next to the Cave's own models. Much higher than theirs means your model lines up poorly, so the probes will transfer less well. Later runs reuse both the download and the mapping.
- **`scores.jsonl`** has one row per prompt and one score per probe. Higher means more likely positive (e.g. more likely to refuse).
- **To measure accuracy**, add a `"label"` (0/1) to each prompt. The command then also prints AUROC per probe. Use `--probes refusal` to run only some probes.
- **`platos-cave info --hub hf:<org>/<Cave>`** lists the Cave's probes and models. `platos-cave <command> --help` lists every option.

### Web GUI
The same steps in a browser, for one Cave:
- **Summary:** the Cave at a glance. Headline numbers; the Cave as an interactive 3-D cloud, each model's held-out anchor prompts drawn next to the Cave's consensus, with each model's alignment error in that space alongside; every model's fit in each probe's space; and each probe's placement and transfer estimate.
![summary](./assets/gui.png)
![cloud](./assets/cloud.png)
- **Run probes and register models:** run probes on a model already in the Cave or a new Hugging Face id, on a dataset saved in the Cave or on new prompts. Shows score distributions and the model's responses to the highest- and lowest-scoring prompts, plus the model's fit when the run added it to the Cave. Labels are optional; with them you also get AUROC.
![register model](./assets/register_models.png)
![probe model](./assets/probe_model.png)
- **Register probe:** prompts plus labels for each Cave model, as paths with `{model}` in them (several, later ones overriding, e.g. hand corrections) or uploaded `<model>.jsonl` files. It checks the labels, trains the probe and shows the transfer estimate. Pushing to Hugging Face is still `push`.
![register probe](./assets/register%20probe.png)

GPU work runs as jobs, one at a time.
```bash
uv sync --extra gui
# on the cluster: prints the SSH tunnel command at the top of its log
HUB=outputs/hubs/<name> sbatch slurm/hub_tool/gui.sbatch
# anywhere else
platos-cave gui --hub hubs/my_hub --port 7860
```
- **Saved datasets:** `register-probe` keeps the prompts and labels it trained on in `<hub>/datasets/<probe>/`, and the Run probes tab can keep new prompts there too. Activations are cached by prompt content, so scoring a saved dataset again on a model that trained the probe needs no model run. Datasets are not pushed.
- **The 3-D cloud** is stored in `<hub>/cloud.pt` (about 1 MB) when a Cave is built or a model is registered. For a Cave built before it existed, add it from the cached anchor activations, on CPU: `platos-cave cloud --hub <hub> --reuse-cache outputs/activations`.


## Caveats
- What we choose to anchor on matters! 
- Some models rotate into the Cave better than others.

## Experiments
`experiments/` holds the research behind the [LessWrong post](<LESSWRONG_POST_URL>): the scripts that build the datasets, cache activations and run each experiment, plus the notebooks that read the results. `slurm/` has the job scripts we ran them with, and `configs/` the model lists and settings.

| Notebook (`experiments/result_notebooks/`) | What it covers |
|---|---|
| `six_models.ipynb` | Headline results on the six-model Cave: Cave validity, refusal and sycophancy transfer, few-label runs, layer rule, and how many seen models a Cave needs |
| `universal_hub.ipynb` | MMLU and refusal in the four-model Cave, built on general-purpose anchors vs. MMLU anchors |
| `sycophancy.ipynb` | Sycophancy: native probes and transfer through the Cave |
| `u4_anchors.ipynb` | How many anchor prompts a Cave needs |
| `universal_mmlu_space.ipynb` | The first experiment: a Cave built on MMLU |
| `refusal_e2_e3.ipynb` | Early refusal experiments: native refusal probes, and transfer through a Cave fit on MMLU only |

Figures in the LessWrong post were generated and cleaned up from `six_models.ipynb`

**Hardware.** Re-running from scratch needs enough GPU memory for the largest model in bf16 (Qwen3-32B, about 64 GB of weights). Models are run one at a time, each freed before the next loads, so a single GPU is enough; with `device_map="auto"` a model can also be split across several smaller GPUs. We cached the models in parallel, one 96–128 GB GPU per model, as Slurm array jobs to save time. Results and outputs (`outputs/`) are not in the repo, so the notebooks need the experiment scripts to be re-run first. Once activations are cached, Cave fitting and probe training run on CPU.

## Contributing
- **Bug reports and fixes** are welcome. Please open an issue to discuss any change before sending a pull request.
- **Share your own Caves and probes** by pushing them to your own Hugging Face account (`platos-cave push --repo <your-hf-username>/<cave-name> --public`) and tagging them `platos-cave`.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, how to report a bug, and what to put in a shared Cave's model card.

## Citation
If you use this work, please cite the LessWrong post:
```bibtex
@misc{rafkin2026platoscave,
  title        = {Plato's Cave: a universal monitoring hub},
  author       = {Rafkin, Emma and Krentz, Emma and Taylor, Tom},
  year         = {2026},
  howpublished = {LessWrong},
  url          = {<LESSWRONG_POST_URL>}
}
```

## Acknowledgments
The initial work on this project was carried out as part of the [AI Alignment Hackathon](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026) in Brazil, organized by the [AI Alignment Foundation](https://aialignmentfoundation.org/) in partnership with [AE Studio](https://ae.studio/).


