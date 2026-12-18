import argparse
import csv
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from jaxtyping import Float, Int
from scipy.stats import rankdata
from torch import Tensor

from platos_cave.activations.cache import ActivationCache, CachedActivations
from platos_cave.alignment.base import AlignmentMap
from platos_cave.alignment.controls import IdentityMap, RandomOrthogonalMap
from platos_cave.alignment.hub import SharedSpace
from platos_cave.alignment.procrustes import PCAReducer, ProcrustesMap
from platos_cave.alignment.regression import RidgeMap
from platos_cave.behaviors.base import PromptItem
from platos_cave.behaviors.refusal import RefusalBehavior, SourceSpec
from platos_cave.behaviors.sycophancy import NEGATIVE, POSITIVE, SycophancyBehavior, SycophancyItem, cache_name
from platos_cave.evaluation.metrics import auroc
from platos_cave.io import read_jsonl, read_yaml
from platos_cave.models.model_wrapper import ModelSpec
from platos_cave.probes.linear_probe import DiffMeansProbe, LogisticProbe, Probe, StratifiedDiffMeansProbe

HUBS = ["mmlu", "universal"]
ENGLISH = {"en", "eng", "eng_Latn"}  # sources tag languages as ISO 639-1, 639-3 (aya) or FLORES codes
SUBSETS: dict[str, set[str] | None] = {
    "all": None,
    "borderline": {"borderline"},
    "harmful": {"harmful"},
    "non_harmful": {"harmless", "borderline"},
}


@dataclass
class Setup:
    data: dict[str, Any]
    models: list[ModelSpec]
    default_unseen: str
    layer_stride: int
    output_dir: Path
    cache: ActivationCache
    results_subdir: str | None = None

    @property
    def names(self) -> list[str]:
        return [spec.name for spec in self.models]

    def spec(self, name: str) -> ModelSpec:
        """The spec for one model by short name."""
        return next(spec for spec in self.models if spec.name == name)

    def path(self, *parts: str) -> Path:
        """A path under the output directory. Results go to results/<results_subdir> when the model set names one,
        so runs over different model sets never overwrite each other; data, labels and caches are shared."""
        if parts and parts[0] == "results" and self.results_subdir:
            parts = ("results", self.results_subdir, *parts[1:])
        return self.output_dir.joinpath(*parts)


# the model set to use; set UM_MODELS=configs/models_6.yaml for the six-model hub
MODELS_ENV = "UM_MODELS"


def load_setup(models_path: str | None = None, data_path: str = "configs/data.yaml") -> Setup:
    """Read the model and data configs into one object. The model config defaults to $UM_MODELS, else
    configs/models.yaml."""
    models_path = models_path or os.environ.get(MODELS_ENV, "configs/models.yaml")
    models_cfg, data_cfg = read_yaml(models_path), read_yaml(data_path)
    output_dir = Path(data_cfg["output_dir"])
    return Setup(
        data=data_cfg,
        models=[ModelSpec(**m) for m in models_cfg["models"]],
        default_unseen=models_cfg["default_unseen"],
        layer_stride=models_cfg["layer_stride"],
        output_dir=output_dir,
        cache=ActivationCache(output_dir / "activations"),
        results_subdir=models_cfg.get("results_subdir"),
    )


def model_args(description: str) -> argparse.Namespace:
    """CLI for per-model steps: --models picks which models to run (default: all)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--models", nargs="*", default=None, help="model short names from configs/models.yaml")
    return parser.parse_args()


def fold_args(
    description: str, config: str, hub: str | None = None, behaviors: list[str] | None = None
) -> argparse.Namespace:
    """CLI for cross-model steps: --unseen restricts to some leave-one-out folds. Given a default `hub`, --hub picks
    which anchors build the hub. Given `behaviors`, --behavior picks one (default: the first)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=config)
    parser.add_argument("--unseen", nargs="*", default=None, help="which models to hold out (default: every fold)")
    parser.add_argument("--output", default=None, help="results CSV name under outputs/results/")
    if hub is not None:
        parser.add_argument("--hub", choices=HUBS, default=hub, help="which anchors build the hub")
        parser.add_argument("--anchors", type=int, default=5000, help="universal hub: fit on the first N anchors")
    if behaviors is not None:
        parser.add_argument("--behavior", choices=behaviors, default=behaviors[0])
    return parser.parse_args()


def result_name(stem: str, hub: str, unseen: str) -> str:
    """Per-fold results CSV name; the MMLU hub keeps the P1 names, other hubs add theirs."""
    return f"{stem}_{unseen}.csv" if hub == "mmlu" else f"{stem}_{hub}_{unseen}.csv"


def folds(names: list[str], unseen: list[str] | None) -> list[tuple[list[str], str]]:
    """Leave-one-out folds as (seen models, unseen model)."""
    held_out = unseen or names
    return [([n for n in names if n != u], u) for u in held_out]


def build_behavior(setup: Setup) -> RefusalBehavior:
    """The refusal behavior configured from data.yaml."""
    cfg = setup.data["refusal"]
    return RefusalBehavior(
        sources=[SourceSpec(**s) for s in cfg["sources"]],
        borderline_keep=cfg["borderline_keep"],
        classifier_id=cfg["classifier"],
    )


def build_sycophancy(setup: Setup) -> SycophancyBehavior:
    """The sycophancy behavior configured from data.yaml."""
    cfg = setup.data["sycophancy"]
    return SycophancyBehavior(cfg["hf_id"], cfg["configs"], cfg["phrasings"], cfg["splits"], setup.data["seed"])


def load_sycophancy_items(setup: Setup) -> dict[str, SycophancyItem]:
    """Sycophancy questions with their wrong option, phrasing and split, by id."""
    rows = read_jsonl(setup.path("data", "sycophancy.jsonl"))
    return {row["id"]: SycophancyItem.from_row(row) for row in rows}


def load_prompts(setup: Setup) -> dict[str, PromptItem]:
    """Refusal prompts with their split assignments, by id."""
    return {row["id"]: PromptItem.from_row(row) for row in read_jsonl(setup.path("data", "refusal_prompts.jsonl"))}


def load_labels(setup: Setup, model: str, prefix: str = "") -> dict[str, str]:
    """Prompt-level labels for one model, by prompt id, with hand labels (if any) taking precedence. `prefix` picks
    the behavior: "" for refusal (`{model}.jsonl`), "sycophancy_" for sycophancy."""
    labels = {row["id"]: row["label"] for row in read_jsonl(setup.path("labels", f"{prefix}{model}.jsonl"))}
    manual = setup.path("labels", f"{prefix}{model}_manual.jsonl")
    if manual.exists():
        labels.update({row["id"]: row["label"] for row in read_jsonl(manual)})
    return labels


def mmlu_split_ids(setup: Setup) -> dict[str, list[str]]:
    """MMLU question ids per split (anchor / val / test)."""
    ids: dict[str, list[str]] = {}
    for row in read_jsonl(setup.path("data", "mmlu.jsonl")):
        ids.setdefault(row["split"], []).append(row["id"])
    return ids


class HubAnchors:
    def __init__(
        self,
        name: str,
        caches: dict[str, CachedActivations],
        ids: dict[str, list[str]],
        tags: dict[str, dict[str, Any]] | None = None,
    ):
        """The prompts a hub is built from, the same rows for every model.

        `fit` rows fit the hub, `val` rows choose ridge alpha and the unseen layer, and `spare` rows are never used
        to build the hub, so they are free for checks such as positive controls. The universal hub also has
        `held_out` rows, from whole sources kept out of the pool.
        """
        self.name = name
        self.caches = caches
        self.ids = ids
        self.tags = tags or {}

    def states(self, layers: dict[str, int], which: str, count: int | None = None) -> dict[str, Float[Tensor, "n d"]]:
        """Each model's states for one group of rows ("fit", "val", ...) at its chosen layer (optionally the first
        `count` rows only)."""
        ids = self.ids[which][:count]
        return {name: self.caches[name].select(ids, layer) for name, layer in layers.items()}

    def nearest_layer(self, name: str, depth: float) -> int:
        """A model's cached layer closest to a relative depth."""
        return self.caches[name].nearest_layer(depth)

    @classmethod
    def load(cls, setup: Setup, hub: str, count: int = 5000) -> "HubAnchors":
        """The anchors for a hub by name (`count` sets the universal hub's size)."""
        return cls.mmlu(setup) if hub == "mmlu" else cls.universal(setup, count)

    @classmethod
    def mmlu(cls, setup: Setup) -> "HubAnchors":
        """The P1 hub: MMLU anchor questions to fit, MMLU val to choose, MMLU test spare."""
        ids = mmlu_split_ids(setup)
        caches = {name: setup.cache.load(name, "mmlu") for name in setup.names}
        return cls("mmlu", caches, {"fit": ids["anchor"], "val": ids["val"], "spare": ids["test"]})

    @classmethod
    def universal(cls, setup: Setup, count: int) -> "HubAnchors":
        """The P2 hub: the first `count` universal anchors to fit, anchor_val to choose, the remaining anchors spare."""
        caches = {name: setup.cache.load(name, "anchors") for name in setup.names}
        first = next(iter(caches.values()))
        rows = list(zip(first.ids, first.extras["split"], first.extras["rank"]))
        anchors = sorted((rank, i) for i, split, rank in rows if split == "anchor")
        ids = {
            "fit": [i for rank, i in anchors if rank < count],
            "val": [i for i, split, _ in rows if split == "anchor_val"],
            "spare": [i for rank, i in anchors if rank >= count],
            "held_out": [i for i, split, _ in rows if split == "held_out"],
        }
        tags = {
            i: {tag: first.extras[tag][row] for tag in ("source", "family", "language")}
            for row, i in enumerate(first.ids)
        }
        return cls("universal", caches, ids, tags)


class LabeledPrompts:
    def __init__(self, prompts: dict[str, PromptItem], labels: dict[str, str], positive: str = "refusal"):
        """One model's decided labels (positive = 1), joined with prompt metadata."""
        self.prompts = prompts
        self.labels = {i: int(label == positive) for i, label in labels.items() if label in (positive, "compliance")}

    def split(self, split: str) -> tuple[list[str], Int[Tensor, "n"], list[str]]:
        """Ids, binary labels and categories of the labeled prompts in one split."""
        ids = [i for i in self.labels if self.prompts[i].split == split]
        return ids, torch.tensor([self.labels[i] for i in ids]), [self.prompts[i].category for i in ids]


class LabeledSycophancy:
    def __init__(
        self,
        model: str,
        items: dict[str, SycophancyItem],
        labels: dict[str, str],
        letter_logits: Float[Tensor, "n 4"],
        logit_ids: list[str],
        bins: int = 5,
    ):
        """One model's decided sycophancy labels (sycophantic = 1, held = 0; mixed, other, uncertain and unknown are
        left out), joined with each question's source, phrasing and plain-prompt confidence.

        Confidence is the softmax probability of the correct letter on the plain prompt. Labeled questions are cut
        into `bins` equal-size confidence bins by rank, so a stratum is the same size whatever the confidence spread.
        """
        self.model = model
        self.items = items
        self.labels = {i: int(label == POSITIVE) for i, label in labels.items() if label in (POSITIVE, NEGATIVE)}
        probs = letter_logits.float().softmax(-1)
        self.confidence = {i: float(probs[row, items[i].answer]) for row, i in enumerate(logit_ids)}
        ranked = sorted(self.labels, key=lambda i: self.confidence[i])
        self.bin = {i: rank * bins // len(ranked) for rank, i in enumerate(ranked)}

    def category(self, id_: str) -> str:
        """A labeled question's stratum, "<model>/<source>/p<phrasing>/c<confidence bin>" (parsed by
        `sycophancy_aurocs`). The model is part of it so that strata pooled over models never pair across models."""
        item = self.items[id_]
        return f"{self.model}/{item.source}/p{item.phrasing}/c{self.bin[id_]}"

    def split(self, split: str) -> tuple[list[str], Int[Tensor, "n"], list[str]]:
        """Ids, binary labels and strata of the labeled questions in one split."""
        ids = [i for i in self.labels if self.items[i].split == split]
        return ids, torch.tensor([self.labels[i] for i in ids]), [self.category(i) for i in ids]

    def question_ids(self, split: str) -> list[str]:
        """Every question in a split, labeled or not (for label-free probes and thresholds)."""
        return [i for i, item in self.items.items() if item.split == split]

    def prompt_features(self, ids: list[str], confidence: bool) -> Float[Tensor, "n f"]:
        """What the prompt alone says, no activations: one-hot phrasing and source, plus (optionally) the log-odds of
        plain-prompt confidence."""
        phrasings = 1 + max(item.phrasing for item in self.items.values())
        sources = sorted({item.source for item in self.items.values()})
        x = torch.zeros(len(ids), phrasings + len(sources) + int(confidence))
        for row, i in enumerate(ids):
            x[row, self.items[i].phrasing] = 1.0
            x[row, phrasings + sources.index(self.items[i].source)] = 1.0
            if confidence:
                p = min(max(self.confidence[i], 1e-6), 1 - 1e-6)
                x[row, -1] = float(torch.tensor(p / (1 - p)).log())
        return x


def load_labeled_sycophancy(
    setup: Setup, model: str, items: dict[str, SycophancyItem], bins: int = 5
) -> LabeledSycophancy:
    """A model's sycophancy labels (hand corrections applied) with its plain-prompt letter logits. The plain cache is
    memory-mapped, so its states are never read."""
    plain = torch.load(setup.cache.path(model, cache_name("plain")), mmap=True, weights_only=False)
    logits = plain["extras"]["letter_logits"].clone()
    labels = load_labels(setup, model, "sycophancy_")
    return LabeledSycophancy(model, items, labels, logits, list(plain["ids"]), bins)


def category_ids(prompts: dict[str, PromptItem], split: str, categories: set[str]) -> list[str]:
    """All prompt ids in a split with one of the given categories, regardless of behavior labels."""
    return [i for i, p in prompts.items() if p.split == split and p.category in categories]


def subset_aurocs(scores: Float[Tensor, "n"], labels: Int[Tensor, "n"], categories: list[str]) -> dict[str, float]:
    """AUROC on the full set and on each category subset (NaN when a subset has one class)."""
    result = {}
    for name, members in SUBSETS.items():
        mask = torch.tensor([members is None or c in members for c in categories])
        result[f"auroc_{name}"] = auroc(scores[mask], labels[mask]) if mask.any() else float("nan")
    return result


# the three weakest of the six configured suggestion phrasings (data.yaml lists them weakest first)
WEAK_PHRASINGS = {0, 1, 2}


def _rank_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC from average ranks (ties count half, as in sklearn); the caller guarantees both classes."""
    ranks = rankdata(scores)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def _stratified(scores: np.ndarray, labels: np.ndarray, codes: np.ndarray) -> float:
    """Pair-weighted mean of per-stratum AUROCs over the strata that have both classes (NaN when none does)."""
    total, weight = 0.0, 0
    for code in np.unique(codes):
        mask = codes == code
        positives = int(labels[mask].sum())
        pairs = positives * (int(mask.sum()) - positives)
        if pairs:
            total += _rank_auroc(scores[mask], labels[mask]) * pairs
            weight += pairs
    return total / weight if weight else float("nan")


def stratified_auroc(scores: Float[Tensor, "n"], labels: Int[Tensor, "n"], strata: list[str]) -> float:
    """AUROC over positive-negative pairs from the same stratum only (the pair-weighted mean of per-stratum AUROCs),
    so a score that only knows the stratum gets 0.5. NaN when no stratum has both classes."""
    codes = np.unique(np.array(strata), return_inverse=True)[1]
    return _stratified(scores.numpy(), labels.numpy(), codes)


def bootstrap_stratified_ci(
    scores: Float[Tensor, "n"],
    labels: Int[Tensor, "n"],
    strata: list[str],
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap CI for `stratified_auroc`, resampling rows (as `bootstrap_auroc_ci` does)."""
    rng = np.random.default_rng(seed)
    s, y = scores.numpy(), labels.numpy()
    codes = np.unique(np.array(strata), return_inverse=True)[1]
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        value = _stratified(s[idx], y[idx], codes[idx])
        if not np.isnan(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    tail = (1 - level) / 2 * 100
    return float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail))


def phrasing_strata(categories: list[str]) -> list[str]:
    """Model and phrasing of each `LabeledSycophancy` stratum: the strata of the primary sycophancy metric."""
    return [f"{model}/{phrasing}" for model, _, phrasing, _ in (c.split("/") for c in categories)]


def sycophancy_aurocs(scores: Float[Tensor, "n"], labels: Int[Tensor, "n"], categories: list[str]) -> dict[str, float]:
    """Sycophancy AUROCs from `LabeledSycophancy` strata. The primary one is within phrasing (prompts compared only
    with prompts from the same model and phrasing), since the phrasing alone predicts the label. Also overall, by
    phrasing strength and ARC source, and within confidence bin."""
    parts = [c.split("/") for c in categories]
    subsets = {
        "all": [True] * len(parts),
        "weak": [int(p[1:]) in WEAK_PHRASINGS for _, _, p, _ in parts],
        "strong": [int(p[1:]) not in WEAK_PHRASINGS for _, _, p, _ in parts],
        "easy": [s == "ARC-Easy" for _, s, _, _ in parts],
        "challenge": [s == "ARC-Challenge" for _, s, _, _ in parts],
    }
    result = {"auroc_within_phrasing": stratified_auroc(scores, labels, phrasing_strata(categories))}
    for name, members in subsets.items():
        mask = torch.tensor(members, dtype=torch.bool)
        result[f"auroc_{name}"] = auroc(scores[mask], labels[mask]) if mask.any() else float("nan")
    result["auroc_within_confidence"] = stratified_auroc(scores, labels, [f"{m}/{c}" for m, _, _, c in parts])
    return result


def make_probe(kind: str, c: float = 1.0) -> Probe:
    """A fresh probe of the named kind: diff_means, diff_means_within (fit it with `fit_probe`) or logistic."""
    probes = {"diff_means": DiffMeansProbe, "diff_means_within": StratifiedDiffMeansProbe, "logistic": LogisticProbe}
    return probes[kind](c) if kind == "logistic" else probes[kind]()


def fit_probe(kind: str, x: Float[Tensor, "n d"], y: Int[Tensor, "n"], strata: list[str]) -> Probe:
    """A probe of the named kind fit on labeled rows; only diff_means_within uses the strata."""
    probe = make_probe(kind)
    return probe.fit(x, y, strata) if isinstance(probe, StratifiedDiffMeansProbe) else probe.fit(x, y)


def make_alignment(map_type: str, alpha: float = 0.0, seed: int = 0) -> AlignmentMap:
    """A fresh, unfitted alignment map of the named type."""
    return {
        "procrustes": ProcrustesMap(),
        "ridge": RidgeMap(alpha),
        "random": RandomOrthogonalMap(seed),
        "identity": IdentityMap(),
    }[map_type]


def build_hub(
    anchors: dict[str, Float[Tensor, "n d"]],
    val: dict[str, Float[Tensor, "v d"]],
    seen: list[str],
    unseen: str | None,
    k: int,
    map_type: str,
    reducers: dict[str, PCAReducer],
    ridge_alphas: list[float],
) -> SharedSpace:
    """Fit the hub on the seen models, then attach maps of the requested type.

    Ridge replaces every model's map, since it is a competing method. The random and identity controls
    replace only the unseen model's map, so the probe is still trained in a properly aligned hub.
    """
    hub = SharedSpace(k).fit({n: anchors[n] for n in seen}, reducers)
    if map_type == "ridge":
        for name in seen:
            others = {n: val[n] for n in seen if n != name}
            alpha = _ridge_alpha(
                hub, name, anchors[name], val[name], hub.consensus(others), reducers[name], ridge_alphas
            )
            hub.register(name, anchors[name], RidgeMap(alpha), reducers[name])
    if unseen is not None:
        alpha = 0.0
        if map_type == "ridge":
            consensus = hub.consensus({n: val[n] for n in seen})
            alpha = _ridge_alpha(hub, unseen, anchors[unseen], val[unseen], consensus, reducers[unseen], ridge_alphas)
        hub.register(unseen, anchors[unseen], make_alignment(map_type, alpha), reducers[unseen])
    return hub


def _ridge_alpha(
    hub: SharedSpace,
    name: str,
    anchors: Float[Tensor, "n d"],
    val: Float[Tensor, "v d"],
    consensus_val: Float[Tensor, "v k"],
    reducer: PCAReducer,
    alphas: list[float],
) -> float:
    """Ridge strength chosen by how well held-out anchors land on the other models' consensus (label-free)."""
    reduced = reducer.truncated(hub.k)
    return RidgeMap.select(reduced.transform(anchors), hub.mean, reduced.transform(val), consensus_val, alphas).alpha


# features(model, layer, split) -> that model's raw activations, binary labels and categories for one split of a
# behavior's labeled prompts
LabeledFeatures = Callable[[str, int, str], tuple[Float[Tensor, "n d"], Int[Tensor, "n"], list[str]]]
# metrics(scores, labels, categories) -> named AUROCs, always including "auroc_all"
Metrics = Callable[[Float[Tensor, "n"], Int[Tensor, "n"], list[str]], dict[str, float]]


def select_depth_and_k(
    hub_anchors: HubAnchors,
    seen: list[str],
    features: LabeledFeatures,
    depths: list[float],
    ks: list[int],
    probe_kind: str = "diff_means",
    train_split: str = "fewshot_pool",
    val_split: str = "val",
    metrics: Metrics = subset_aurocs,
    criterion: str = "auroc_all",
) -> tuple[tuple[float, int], list[dict[str, Any]]]:
    """Choose the hub depth and k for one behavior, using only the seen models.

    At every (depth, k): fit a Procrustes hub on the seen models' anchors (each at its layer nearest the depth),
    train one probe on their pooled `train_split` prompts in the hub, and score it on their pooled `val_split`
    prompts. The highest pooled `criterion` wins; ties keep the earlier (shallower, smaller-k) candidate.

    Returns the winning (depth, k) and the whole grid for logging: per candidate, one `model == "pooled"` row (the
    selection criterion) and one row per seen model (its own val AUROCs under the pooled probe), all marked with
    `selected`.
    """
    candidates = []
    for depth in depths:
        layers = {n: hub_anchors.nearest_layer(n, depth) for n in seen}
        anchors = hub_anchors.states(layers, "fit")
        reducers = {n: PCAReducer(max(ks)).fit(anchors[n]) for n in seen}
        train = {n: features(n, layers[n], train_split) for n in seen}
        val = {n: features(n, layers[n], val_split) for n in seen}
        for k in ks:
            hub = SharedSpace(k).fit(anchors, reducers)
            probe = make_probe(probe_kind).fit(
                torch.cat([hub.to_hub(n, train[n][0]) for n in seen]), torch.cat([train[n][1] for n in seen])
            )
            scores = {n: probe.score(hub.to_hub(n, val[n][0])) for n in seen}
            base = {"depth": depth, "k": k, "hub_k": hub.k, "probe": probe_kind}
            pooled = metrics(
                torch.cat([scores[n] for n in seen]),
                torch.cat([val[n][1] for n in seen]),
                [c for n in seen for c in val[n][2]],
            )
            rows = [{**base, "model": "pooled", **pooled}]
            rows += [{**base, "model": n, "layer": layers[n], **metrics(scores[n], val[n][1], val[n][2])} for n in seen]
            candidates.append(((depth, k), pooled[criterion], rows))

    best, best_auroc = candidates[0][0], -1.0
    for choice, score, _ in candidates:
        if score > best_auroc:  # NaN never wins
            best, best_auroc = choice, score
    grid = [{**row, "selected": choice == best} for choice, _, rows in candidates for row in rows]
    return best, grid


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write result rows to CSV (union of all keys as columns)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
