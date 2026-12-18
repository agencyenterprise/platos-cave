import json
import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from platos_cave.gui.hub_view import HubView
from platos_cave.hub import workflow
from platos_cave.hub.datasets import DatasetLibrary
from platos_cave.hub.prompts import PromptSet, load_model_labels, parse_label
from platos_cave.hub.universal_hub import UniversalHub, space_name
from platos_cave.io import read_jsonl, write_jsonl
from platos_cave.models.model_wrapper import ModelSpec

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")  # model and probe names become file names


@dataclass
class MonitorRequest:
    model: str
    spec: ModelSpec | None  # given for a model the hub doesn't have yet, so it is registered first
    prompts: str
    probes: list[str]
    split: str | None = None
    labels: str | None = None  # this model's own labels (JSONL id, label), for AUROC
    positive: str | None = None
    negative: str | None = None
    n_examples: int = 5  # highest- and lowest-scoring prompts per probe to generate responses for
    max_new_tokens: int = 256


@dataclass
class MonitorRun:
    dir: Path
    meta: dict[str, Any]
    summary: list[dict[str, Any]]
    scores: list[dict[str, Any]]
    examples: list[dict[str, Any]]

    @classmethod
    def load(cls, run_dir: str | Path) -> "MonitorRun":
        """A finished run written by `run_monitor`."""
        run_dir = Path(run_dir)
        examples = run_dir / "examples.jsonl"
        return cls(
            run_dir,
            json.loads((run_dir / "meta.json").read_text()),
            read_jsonl(run_dir / "summary.jsonl"),
            read_jsonl(run_dir / "scores.jsonl"),
            read_jsonl(examples) if examples.exists() else [],
        )


def check_name(name: str, what: str) -> str:
    """`name` if it is safe to use as a file name, else a ValueError."""
    if not NAME.match(name or ""):
        raise ValueError(f"{what} must be letters, digits, '_', '.' or '-' (got {name!r})")
    return name


def monitor_dir(results_dir: str | Path, model: str) -> Path:
    """A new, timestamped directory for one monitor run of a model."""
    return Path(results_dir) / "monitor" / model / time.strftime("%Y%m%d-%H%M%S")


def list_monitor_runs(results_dir: str | Path) -> list[str]:
    """Finished monitor runs as "<model>/<timestamp>", newest first."""
    root = Path(results_dir) / "monitor"
    runs = [p.parent for p in root.glob("*/*/summary.jsonl")]
    return [f"{p.parent.name}/{p.name}" for p in sorted(runs, key=lambda p: p.name, reverse=True)]


def run_monitor(hub_dir: str | Path, store: workflow.StateStore, request: MonitorRequest, out_dir: Path) -> Path:
    """Score prompts with a hub's probes on one model (registering it first if new), then generate the model's
    responses to each probe's highest- and lowest-scoring prompts so the scores can be read against what it says.

    The run's inputs are copied into `out_dir`, so it stays readable after the uploads are gone.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = out_dir / "prompts.jsonl"
    shutil.copy(request.prompts, prompts)
    label_files = None
    if request.labels:
        shutil.copy(request.labels, out_dir / "labels.jsonl")
        label_files = [str(out_dir / "labels.jsonl")]
    meta = {**asdict(request), "spec": asdict(request.spec) if request.spec else None, "started": time.time()}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))

    summary = workflow.evaluate(
        hub_dir, request.model, prompts, store, request.probes or None, label_files, request.split,
        request.positive, request.negative, out_dir / "scores.jsonl", request.spec,
    )  # fmt: skip
    examples = pick_examples(
        read_jsonl(out_dir / "scores.jsonl"), [row["probe"] for row in summary], request.n_examples
    )
    if examples:
        prompt_set = PromptSet.load(prompts)
        ids = sorted({row["id"] for row in examples})
        spec = UniversalHub.load(hub_dir).models[request.model].spec if request.spec is None else request.spec
        print(f"{request.model}: generating responses to {len(ids)} example prompts")
        responses = store.model(spec).generate(
            [prompt_set.messages[i] for i in ids], request.max_new_tokens, batch_size=store.batch_size
        )
        by_id = {i: r[0] for i, r in zip(ids, responses)}
        examples = [{**row, "prompt": prompt_set.messages[row["id"]], "response": by_id[row["id"]]} for row in examples]
    write_jsonl(out_dir / "examples.jsonl", examples)
    write_jsonl(out_dir / "summary.jsonl", summary)  # written last: its presence marks a finished run
    return out_dir


def pick_examples(scores: list[dict[str, Any]], probes: list[str], n: int) -> list[dict[str, Any]]:
    """Per probe, the `n` highest- and `n` lowest-scoring prompts (fewer if there are not 2n prompts)."""
    examples = []
    for probe in probes:
        ranked = sorted(scores, key=lambda row: row[probe], reverse=True)
        n_side = min(n, len(ranked) // 2)
        for side, rows in (("highest", ranked[:n_side]), ("lowest", ranked[::-1][:n_side])):
            for rank, row in enumerate(rows, 1):
                examples.append(
                    {
                        "probe": probe,
                        "side": side,
                        "rank": rank,
                        "id": row["id"],
                        "score": row[probe],
                        "label": row["label"],
                    }
                )
    return examples


def stage_probe(
    results_dir: str | Path,
    name: str,
    prompts: str,
    label_files: list[str],
    models: list[str],
    labels_template: str | None = None,
) -> tuple[Path, list[str]]:
    """Copy a probe's prompts and labels to results/probes/<name>/: prompts.jsonl and labels/<model>.jsonl. Uploaded
    label files are matched to hub models by file name. `labels_template` is one or more paths on this machine with
    {model} in them, separated by commas or new lines, filled in for every hub model; a later file's rows override an
    earlier one's (e.g. hand corrections after the automatic labels), and uploads override them all. Returns the
    directory and the uploads that match no model."""
    stage = Path(results_dir) / "probes" / check_name(name, "probe name")
    templates = [t.strip() for t in re.split(r"[,\n]", labels_template or "") if t.strip()]
    if missing := [t for t in templates if "{model}" not in t]:
        raise ValueError(f"each labels path needs {{model}} in it, e.g. outputs/labels/{{model}}.jsonl: {missing[0]}")
    shutil.rmtree(stage, ignore_errors=True)
    (stage / "labels").mkdir(parents=True)
    shutil.copy(prompts, stage / "prompts.jsonl")
    files = {model: [t.format(model=model) for t in templates] for model in models}
    unmatched = []
    for path in label_files:
        if Path(path).stem in files:
            files[Path(path).stem].append(path)
        else:
            unmatched.append(Path(path).name)
    for model, paths in files.items():
        rows = {
            str(row["id"]): {"id": row["id"], "label": row["label"]}
            for path in paths
            if Path(path).exists()
            for row in read_jsonl(path)
        }
        if rows:
            write_jsonl(stage / "labels" / f"{model}.jsonl", list(rows.values()))
    return stage, unmatched


def dataset_rows(view: HubView, store: workflow.StateStore | None) -> list[dict[str, Any]]:
    """One row per dataset saved in the hub: where it came from, its size and splits, which models have labels for
    it, and which models already have activations for it at their probes' layers (scoring those needs no model run)."""
    library = DatasetLibrary(view.dir)
    rows = []
    for name in library.names():
        info = library.describe(name)
        prompts = PromptSet.load(library.prompts_path(name))
        cached = [m for m in view.models if store is not None and has_activations(view, store, m, prompts)]
        labels = info["label_models"] + (["every model (label column)"] if info["prompt_labels"] else [])
        rows.append(
            {
                "dataset": name,
                "from": info["source"],
                "prompts": info["prompts"],
                "splits": " · ".join(f"{s} {n}" for s, n in info["splits"].items()),
                "labels for": ", ".join(labels) or "none",
                "activations cached for": ", ".join(cached) or "none yet",
            }
        )
    return rows


def has_activations(view: HubView, store: workflow.StateStore, model: str, prompts: PromptSet) -> bool:
    """Whether a hub model's activations on every prompt in a file are cached at the layers its probes read."""
    layers = sorted({view.models[model]["layers"][space_name(tuple(p["space"]))] for p in view.probes.values()})
    spec = ModelSpec(**view.models[model]["spec"])
    name = workflow.prompt_cache_name(prompts)
    return store.find(spec, name, prompts.ids, lambda _: layers, store.reuse_prompts) is not None


def save_dataset(
    hub_dir: str | Path, name: str, prompts_path: str, model: str, labels_path: str | None, positive, negative
) -> Path:
    """Keep newly given prompts (and the monitored model's labels for them) in the hub's dataset library."""
    library = DatasetLibrary(hub_dir)
    if check_name(name, "dataset name") in library.names():
        raise ValueError(f"the hub already has a dataset named {name}")
    prompts = PromptSet.load(prompts_path)
    labels = load_model_labels([labels_path], model, positive, negative) if labels_path else {}
    meta = {"source": f"given when monitoring {model}", "prompts_from": str(prompts_path)}
    splits = {i: prompts.splits.get(i) for i in prompts.ids}
    return library.save(name, prompts, splits, {model: labels} if labels else {}, meta)


@dataclass
class LabelSettings:
    positive: str | None = None
    negative: str | None = None
    train_split: str = "train"
    val_split: str = "val"
    val_fraction: float = 0.2
    min_per_class: int = 10  # per model, in each of train and val


def check_labels(hub: HubView, stage: Path, settings: LabelSettings) -> list[dict[str, Any]]:
    """Per hub model: how many usable labels it has, class counts in train and val, and whether it can train the
    probe. Labels come from the prompts file's `label` column and/or labels/<model>.jsonl (which wins)."""
    prompts = PromptSet.load(stage / "prompts.jsonl")
    train_ids, val_ids = prompts.train_val(settings.train_split, settings.val_split, settings.val_fraction)
    used = set(train_ids) | set(val_ids)
    rows = []
    for model in hub.models:
        file = stage / "labels" / f"{model}.jsonl"
        template = [str(stage / "labels" / "{model}.jsonl")]
        labels = {**prompts.labels, **load_model_labels(template, model, settings.positive, settings.negative)}
        labels = {i: y for i, y in labels.items() if i in used}
        dropped = 0
        if file.exists():
            dropped = sum(
                1 for r in read_jsonl(file) if parse_label(r["label"], settings.positive, settings.negative) is None
            )
        counts = {
            f"{split} {cls}": sum(1 for i in ids if labels.get(i) == y)
            for split, ids in (("train", train_ids), ("val", val_ids))
            for cls, y in (("+", 1), ("-", 0))
        }
        if not labels:
            status = "no labels"
        elif min(counts.values()) < settings.min_per_class:
            status = f"⚠ excluded: fewer than {settings.min_per_class} of a class in train or val"
        else:
            status = "✓ trains the probe"
        rows.append(
            {
                "model": model,
                "role": "seen" if hub.models[model]["seen"] else "registered",
                "labeled": len(labels),
                "dropped (unparsed)": dropped,
                **counts,
                "status": status,
            }
        )
    return rows


def register_probe(
    hub_dir: str | Path,
    store: workflow.StateStore,
    name: str,
    stage: Path,
    models: list[str],
    kind: str,
    settings: LabelSettings,
) -> str:
    """Train and save a probe from staged uploads on the given hub models, with its leave-one-model-out transfer
    estimate, and record where its labels came from in provenance.json next to the staged files."""
    provenance = {
        "probe": name,
        "labels": "uploaded per-model label files and/or the prompts file's label column",
        "label_files": sorted(p.name for p in (stage / "labels").glob("*.jsonl")),
        "trained_on": models,
        "kind": kind,
        **asdict(settings),
        "registered": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (stage / "provenance.json").write_text(json.dumps(provenance, indent=1))
    workflow.register_probe(
        hub_dir, name, stage / "prompts.jsonl", store, [str(stage / "labels" / "{model}.jsonl")], models, kind,
        settings.train_split, settings.val_split, settings.val_fraction, settings.positive, settings.negative,
    )  # fmt: skip
    return name
