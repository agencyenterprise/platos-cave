import gc
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, snapshot_download

from platos_cave.activations.cache import ActivationCache, CachedActivations
from platos_cave.data.anchor_pool import AnchorPool, AnchorSourceSpec, print_coverage
from platos_cave.data.dedup import NgramIndex
from platos_cave.evaluation.metrics import auroc, bootstrap_auroc_ci
from platos_cave.hub.datasets import DatasetLibrary
from platos_cave.hub.prompts import PromptSet, load_model_labels
from platos_cave.hub.universal_hub import HubProbe, UniversalHub, labels_tensor
from platos_cave.io import read_jsonl, read_yaml, write_jsonl
from platos_cave.models.model_wrapper import Messages, ModelSpec, ModelWrapper

DEFAULT_DEPTHS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DEFAULT_KS = [128, 256, 512, 1024]
ANCHORS = "anchors"  # cache name of anchor activations, the same as the research caches so those can be reused

LayersFor = Callable[[int], list[int]]  # num_layers -> blocks to read
HF_PREFIX = "hf:"  # --hub hf:<org>/<name>[@revision] reads a hub from the Hugging Face Hub
NOT_PUSHED = [
    "cache/*",
    "datasets/*",
    "scores*",
    "summary*",
]  # activations, saved prompts and labels, and results stay out of a pushed hub


def extract_states(
    model: ModelWrapper,
    ids: list[str],
    conversations: list[Messages],
    layers_for: LayersFor,
    batch_size: int = 8,
) -> CachedActivations:
    """Read a loaded model's residual stream at the last prompt token, at the blocks `layers_for` picks."""
    layers = layers_for(model.num_layers)
    # longest first: batches of similar length waste less padding, and running out of memory shows up at once
    order = sorted(range(len(conversations)), key=lambda i: -len(json.dumps(conversations[i])))
    sorted_states, _ = model.last_token_states([conversations[i] for i in order], layers, batch_size)
    states = torch.empty_like(sorted_states)
    states[torch.tensor(order)] = sorted_states  # back to the callers' order
    return CachedActivations(states, layers, list(ids), model.num_layers)


class StateStore:
    def __init__(
        self,
        cache_dir: str | Path,
        reuse: list[str | Path] | None = None,
        batch_size: int = 8,
        device: str = "auto",
        reuse_prompts: str | None = None,
    ):
        """Gets activations from a cache when one covers the request, else runs the model and caches the result.

        New activations are only written to `cache_dir`; `reuse` caches (e.g. the research runs' outputs/activations)
        are only read, so they are never overwritten. `reuse_prompts` names the dataset in the reuse caches that holds
        the probe and evaluation prompts (e.g. "refusal"); it must have been cached with the same prompt text.
        """
        self.cache = ActivationCache(cache_dir)
        self.reuse = [ActivationCache(path) for path in reuse or []]
        self.batch_size = batch_size
        self.device = device
        self.reuse_prompts = reuse_prompts
        self.loaded: ModelWrapper | None = None

    def model(self, spec: ModelSpec) -> ModelWrapper:
        """The model for `spec`, kept loaded so later requests for it don't load it again; loading another model
        frees the previous one first, so only one is ever in memory."""
        if self.loaded is None or self.loaded.spec != spec:
            self.loaded = None
            gc.collect()
            torch.cuda.empty_cache()
            self.loaded = ModelWrapper(spec, self.device)
        return self.loaded

    def find(
        self, spec: ModelSpec, dataset: str, ids: list[str], layers_for: LayersFor, reuse_as: str | None = None
    ) -> CachedActivations | None:
        """Cached states covering these prompts and blocks, without ever running the model (None if there are none).
        In the reuse caches, the dataset is looked up as `reuse_as` when given."""
        lookups = [(self.cache, dataset)] + [(cache, reuse_as or dataset) for cache in self.reuse]
        for cache, name in lookups:
            if cache.exists(spec.name, name):
                cached = cache.load(spec.name, name, mmap=True)
                if set(ids) <= set(cached.ids) and set(layers_for(cached.num_layers)) <= set(cached.layers):
                    cached.extras["found_in"] = str(cache.path(spec.name, name))
                    return cached
        return None

    def get(
        self,
        spec: ModelSpec,
        dataset: str,
        ids: list[str],
        conversations: list[Messages],
        layers_for: LayersFor,
        reuse_as: str | None = None,
    ) -> CachedActivations:
        """One model's states for these prompts at the blocks `layers_for` picks: from a cache if one covers them,
        else by running the model (and caching the result)."""
        cached = self.find(spec, dataset, ids, layers_for, reuse_as)
        if cached is not None:
            print(f"{spec.name}: using cached {cached.extras['found_in']}")
            return cached
        print(f"{spec.name}: extracting {dataset} for {len(ids)} prompts")
        cached = extract_states(self.model(spec), ids, conversations, layers_for, self.batch_size)
        self.cache.save(spec.name, dataset, cached)
        return cached


def resolve_hub(hub: str | Path, local_dir: str | Path | None = None) -> Path:
    """A hub's local directory. `hf:<org>/<name>[@revision]` downloads the hub from the Hugging Face Hub into
    `local_dir` (default hubs/<name>) the first time; later calls reuse that copy, so models and probes registered
    in it are kept. Anything else is a local directory."""
    hub = str(hub)
    if not hub.startswith(HF_PREFIX):
        return Path(hub)
    repo_id, _, revision = hub.removeprefix(HF_PREFIX).partition("@")
    target = Path(local_dir or Path("hubs") / repo_id.split("/")[-1])
    if not (target / "hub.json").exists():
        print(f"downloading hub {repo_id} to {target}")
        snapshot_download(repo_id, revision=revision or None, local_dir=target)
        shutil.rmtree(target / ".cache", ignore_errors=True)  # huggingface_hub's download bookkeeping
    return target


def push_hub(hub_dir: str | Path, repo_id: str, private: bool = True) -> str:
    """Upload a hub to a Hugging Face model repo (created if needed; private by default), without its activation
    cache or results, so others can use it with `--hub hf:<repo_id>`."""
    api = HfApi()
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(hub_dir), repo_id=repo_id, ignore_patterns=NOT_PUSHED)
    return f"https://huggingface.co/{repo_id}"


def build_anchor_pool(
    config: str | Path, output: str | Path, exclude: list[str | Path] | None = None, sources: list[str] | None = None
) -> None:
    """Build a wide, shallow anchor pool from an anchors config (see configs/anchors.yaml) and write it as JSONL.

    Anchors that overlap any prompt in the `exclude` files (JSONL with `text` or `messages`, or plain text with one
    prompt per line) are dropped, so the hub is never fit on prompts you will evaluate monitors on.
    """
    cfg = read_yaml(config)
    specs = [AnchorSourceSpec(**s) for s in cfg["sources"] if sources is None or s["name"] in sources]
    index = NgramIndex(exclusion_texts(exclude or []), cfg["dedup"]["ngram"], cfg["dedup"]["min_words"])
    pool = AnchorPool(specs, **cfg["pool"])
    items = pool.build(index)
    write_jsonl(output, [item.to_row() for item in items])
    print_coverage(items, pool.dropped)
    print(f"wrote {len(items)} prompts to {output}")


def exclusion_texts(paths: list[str | Path]) -> list[str]:
    """Prompt texts from JSONL (`text`, or the turns of `messages`) or plain-text files (one prompt per line)."""
    texts = []
    for path in map(Path, paths):
        if path.suffix == ".jsonl":
            for row in read_jsonl(path):
                texts.append(row["text"] if "text" in row else "\n".join(t["content"] for t in row["messages"]))
        else:
            texts += [line for line in path.read_text().splitlines() if line.strip()]
    return texts


def anchor_rows(path: str | Path, val_every: int = 11) -> tuple[list[dict], list[dict]]:
    """(fit candidates, val) anchor rows in rank order. Rows from `build_anchor_pool` carry their split and rank;
    a plain prompts file has none, so every `val_every`-th row is held out as val."""
    fit, val = [], []
    for position, row in enumerate(read_jsonl(path)):
        if "messages" not in row:
            row["messages"] = [{"role": "user", "content": row["text"]}]
        split = row.get("split", "anchor_val" if position % val_every == val_every - 1 else "anchor")
        row.setdefault("rank", len(fit) if split == "anchor" else len(val))
        if split == "anchor":
            fit.append(row)
        elif split == "anchor_val":
            val.append(row)
    return sorted(fit, key=lambda r: r["rank"]), sorted(val, key=lambda r: r["rank"])


def hub_anchors(hub_dir: str | Path) -> tuple[list[str], list[Messages]]:
    """The ids and prompts of the anchors a hub was built on, fit rows first, in the hub's row order."""
    rows = read_jsonl(Path(hub_dir) / "anchors.jsonl")
    return [row["id"] for row in rows], [row["messages"] for row in rows]


def load_specs(path: str | Path, names: list[str] | None = None) -> list[ModelSpec]:
    """Model specs from a YAML file with a `models:` list (name, hf_id, optional template_kwargs)."""
    specs = [ModelSpec(**m) for m in read_yaml(path)["models"]]
    unknown = set(names or []) - {s.name for s in specs}
    if unknown:
        raise ValueError(f"not in {path}: {sorted(unknown)}")
    return [s for s in specs if names is None or s.name in names]


def build_hub(
    hub_dir: str | Path,
    specs: list[ModelSpec],
    anchors: str | Path,
    store: StateStore,
    n_anchors: int = 5000,
    n_val: int | None = None,
    depths: list[float] | None = None,
    ks: list[int] | None = None,
    layer_stride: int = 2,
    unseen_window: float = 1.0,
    cache_only: bool = False,
) -> UniversalHub | None:
    """Cache every model's anchor activations, then fit the hub on all of them and save it to `hub_dir`.

    With `cache_only`, stop after caching, so each model can be cached in its own GPU job; a final call without it
    (no GPU needed) fits the hub from the caches.
    """
    fit_rows, val_rows = anchor_rows(anchors)
    fit_rows, val_rows = fit_rows[:n_anchors], val_rows[:n_val]
    if len(fit_rows) < n_anchors:
        print(f"warning: only {len(fit_rows)} fit anchors available (asked for {n_anchors})")
    hub = UniversalHub(
        depths or DEFAULT_DEPTHS,
        ks or DEFAULT_KS,
        [r["id"] for r in fit_rows],
        [r["id"] for r in val_rows],
        layer_stride,
        unseen_window,
    )
    rows = [{"id": r["id"], "messages": r["messages"], "role": "fit"} for r in fit_rows]
    rows += [{"id": r["id"], "messages": r["messages"], "role": "val"} for r in val_rows]
    write_jsonl(Path(hub_dir) / "anchors.jsonl", rows)

    ids, conversations = hub_anchors(hub_dir)
    states = {s.name: store.get(s, ANCHORS, ids, conversations, hub.seen_layers) for s in specs}
    if cache_only:
        return None
    hub.fit(specs, states)
    hub.save(hub_dir)
    print(hub.summary())
    return hub


def register_model(hub_dir: str | Path, spec: ModelSpec, store: StateStore) -> UniversalHub:
    """Map an unseen model into a saved hub from the hub's own anchors (no labels), and save the hub."""
    hub = UniversalHub.load(hub_dir)
    add_model(hub, hub_dir, spec, store)
    return hub


def add_model(hub: UniversalHub, hub_dir: str | Path, spec: ModelSpec, store: StateStore) -> None:
    """Register `spec` into a loaded hub from its anchors, save the hub, and print how well the model lines up."""
    ids, conversations = hub_anchors(hub_dir)
    states = store.get(spec, ANCHORS, ids, conversations, hub.unseen_layers)
    hub.register_model(spec, states)
    hub.save(hub_dir)
    print(registration_report(hub, spec.name))


def backfill_cloud(hub_dir: str | Path, store: StateStore) -> list[str]:
    """Add the GUI's 3-D picture to a hub saved before it existed, from cached anchor activations only (no model is
    run). Returns the models it could not place for want of a cache."""
    hub = UniversalHub.load(hub_dir)
    ids, _ = hub_anchors(hub_dir)
    anchors, missing = {}, []
    for name, model in hub.models.items():
        cached = store.find(model.spec, ANCHORS, ids, lambda _, n=name: hub.model_layers(n))
        if cached is None:
            missing.append(name)
        else:
            anchors[name] = cached
    hub.place_all_in_cloud(anchors)
    hub.save(hub_dir)
    print(f"placed {sorted(anchors)} in the cloud" + (f"; no cached anchors for {missing}" if missing else ""))
    return missing


def registration_report(hub: UniversalHub, name: str) -> str:
    """Per hub: the block chosen for a registered model and its alignment error, next to the seen models' range.

    The error is the relative distance of held-out anchors from the seen models' consensus, so a registered model
    well above the seen models' range lines up with the hub worse than they do.
    """
    lines = [f"{name}: block and held-out alignment error per (depth, k); seen models' range in brackets"]
    for key in hub.keys:
        seen = [hub.models[m].alignment_error[key] for m in hub.seen]
        model = hub.models[name]
        lines.append(
            f"  depth {key[0]:<4g} k {key[1]:<5} block {model.layers[key]:<3} "
            f"error {model.alignment_error[key]:.3f}  [{min(seen):.3f}, {max(seen):.3f}]"
        )
    return "\n".join(lines)


def prompt_cache_name(prompts: PromptSet) -> str:
    """Cache name for a prompt file's activations: its content, so a copy of the file (e.g. a saved dataset used
    again in the GUI) finds them too."""
    return f"prompts-{prompts.fingerprint(prompts.ids)[:16]}"


def prompt_states(
    hub: UniversalHub, store: StateStore, model: str, prompts: PromptSet, layers: list[int]
) -> CachedActivations:
    """A hub model's activations on every prompt in a file, at the given blocks. The whole file is run (not just the
    prompts asked for), so one cache serves every split of it."""
    conversations = [prompts.messages[i] for i in prompts.ids]
    spec = hub.models[model].spec
    return store.get(
        spec, prompt_cache_name(prompts), prompts.ids, conversations, lambda _: layers, store.reuse_prompts
    )


def register_probe(
    hub_dir: str | Path,
    name: str,
    prompts_path: str | Path,
    store: StateStore,
    label_files: list[str] | None = None,
    models: list[str] | None = None,
    kind: str = "diff_means",
    train_split: str = "train",
    val_split: str = "val",
    val_fraction: float = 0.2,
    positive: str | None = None,
    negative: str | None = None,
) -> HubProbe:
    """Train a probe in a saved hub from labeled prompts on some hub models (default: the seen ones), and save it.

    Labels come from a `label` column in the prompts file (the same for every model) and/or per-model label files
    (`label_files` are templates with `{model}`; behavior labels usually differ by model).
    """
    hub = UniversalHub.load(hub_dir)
    prompts = PromptSet.load(prompts_path)
    train_ids, val_ids = prompts.train_val(train_split, val_split, val_fraction)
    used = set(train_ids) | set(val_ids)
    labels = {}
    for model in models or hub.seen:
        model_labels = {**prompts.labels, **load_model_labels(label_files or [], model, positive, negative)}
        model_labels = {i: y for i, y in model_labels.items() if i in used}
        if model_labels:
            labels[model] = model_labels
        else:
            print(f"warning: no labels for {model}; it does not train the probe")
    if not labels:
        raise ValueError("no model has labels for the train and val prompts")

    # keep the prompts and labels in the hub, so the probe can be scored on them again (and their cache reused)
    splits = {**{i: train_split for i in train_ids}, **{i: val_split for i in val_ids}}
    meta = {
        "source": f"training data of probe {name}",
        "probe": name,
        "prompts_from": str(prompts_path),
        "label_files": label_files or [],
        "positive": positive,
        "negative": negative,
        "train_split": train_split,  # the probe trained on these prompts, for the models with labels
        "val_split": val_split,
    }
    prompts = PromptSet.load(DatasetLibrary(hub_dir).save(name, prompts, splits, labels, meta))
    states = {model: prompt_states(hub, store, model, prompts, hub.model_layers(model)) for model in labels}
    probe = hub.register_probe(name, states, labels, train_ids, val_ids, kind)
    if len(labels) > 1:
        probe.transfer = transfer_estimate(hub, states, labels, train_ids, val_ids, kind)
    hub.save(hub_dir)
    counts = {m: f"{sum(y.values())}/{len(y)} positive" for m, y in labels.items()}
    print(f"probe {name}: trained on {counts}")
    print(f"probe {name}: {kind} at depth {probe.space[0]}, k {probe.space[1]}, pooled val AUROC {probe.val_auroc:.3f}")
    for row in probe.transfer:
        print(
            f"probe {name}: transfer to held-out {row['held_out']}: AUROC {row['auroc']:.3f} "
            f"[{row['auroc_ci_low']:.3f}, {row['auroc_ci_high']:.3f}] at depth {row['depth']}, k {row['k']}"
        )
    return probe


def transfer_estimate(
    hub: UniversalHub,
    states: dict[str, CachedActivations],
    labels: dict[str, dict[str, int]],
    train_ids: list[str],
    val_ids: list[str],
    kind: str = "diff_means",
) -> list[dict[str, Any]]:
    """Leave-one-model-out estimate of how well a probe works on a model it was not trained on.

    For each labeled model, a probe is fit on the other models only (choosing its depth and k on their val prompts
    too), then scored on the held-out model's val prompts, which no training model trained on. Needs labels only for
    hub models, so it works for behaviors with no labeler for new models. The held-out model still helped fit the
    shared spaces when it is a seen model, so this is an optimistic stand-in for a model registered afterwards.
    """
    rows = []
    for held_out, held_out_labels in labels.items():
        others = {m: y for m, y in labels.items() if m != held_out}
        try:
            probe = hub.fit_probe(f"without-{held_out}", states, others, train_ids, val_ids, kind)
        except ValueError as error:
            print(f"warning: no transfer estimate for held-out {held_out}: {error}")
            continue
        ids = [i for i in val_ids if i in held_out_labels]
        y = labels_tensor(held_out_labels, ids)
        scores = probe.score(hub.to_hub(held_out, probe.space, states[held_out], ids))
        low, high = bootstrap_auroc_ci(scores, y)
        rows.append(
            {
                "held_out": held_out,
                "trained_on": probe.trained_on,
                "depth": probe.space[0],
                "k": probe.space[1],
                "n": len(ids),
                "positives": int(y.sum()),
                "auroc": auroc(scores, y),
                "auroc_ci_low": low,
                "auroc_ci_high": high,
            }
        )
    return rows


def evaluate(
    hub_dir: str | Path,
    model: str,
    prompts_path: str | Path,
    store: StateStore,
    probes: list[str] | None = None,
    label_files: list[str] | None = None,
    split: str | None = None,
    positive: str | None = None,
    negative: str | None = None,
    scores_path: str | Path | None = None,
    spec: ModelSpec | None = None,
) -> list[dict[str, Any]]:
    """Score prompts on a hub model with registered probes; with labels, also report AUROC per probe.

    A model the hub doesn't have yet is registered first when its `spec` is given (no labels; the model is loaded
    once for both steps). Labels are the evaluated model's own (from the prompts file's `label` column and/or
    `label_files`), so they should describe the behavior the named probes monitor.
    """
    hub = UniversalHub.load(hub_dir)
    if model not in hub.models:
        if spec is None:
            raise ValueError(f"{model} is not in the hub; give its Hugging Face id to register it")
        print(f"{model} is not in the hub yet: registering it first")
        add_model(hub, hub_dir, spec, store)
    probes = probes or sorted(hub.probes)
    prompts = PromptSet.load(prompts_path)
    ids = prompts.split_ids(split)
    layers = hub.model_layers(model, [hub.probes[p].space for p in probes])
    states = prompt_states(hub, store, model, prompts, layers)
    scores = {p: hub.score(p, model, states, ids) for p in probes}

    labels = {**prompts.labels, **load_model_labels(label_files or [], model, positive, negative)}
    labeled = [i for i in ids if i in labels]
    rows = [
        {"id": i, "label": labels.get(i), **{p: float(scores[p][row]) for p in probes}} for row, i in enumerate(ids)
    ]
    if scores_path:
        write_jsonl(scores_path, rows)

    summary = []
    for p in probes:
        probe = hub.probes[p]
        result = {
            "probe": p,
            "model": model,
            "depth": probe.space[0],
            "k": probe.space[1],
            "block": hub.models[model].layers[probe.space],
            "n": len(ids),
        }
        if labeled:
            y = labels_tensor(labels, labeled)
            s = torch.tensor([r[p] for r in rows if r["id"] in labels])
            low, high = bootstrap_auroc_ci(s, y)
            result |= {"n_labeled": len(labeled), "positives": int(y.sum()), "auroc": auroc(s, y)}
            result |= {"auroc_ci_low": low, "auroc_ci_high": high}
        summary.append(result)
    return summary
