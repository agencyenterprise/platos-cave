import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from jaxtyping import Float, Int
from torch import Tensor

from platos_cave.activations.cache import CachedActivations
from platos_cave.alignment.hub import SharedSpace
from platos_cave.alignment.procrustes import PCAReducer, ProcrustesMap
from platos_cave.evaluation.metrics import auroc
from platos_cave.models.model_wrapper import ModelSpec
from platos_cave.probes.linear_probe import DiffMeansProbe, LogisticProbe, Probe

SpaceKey = tuple[float, int]  # (relative depth, k)
PROBE_KINDS = {"diff_means": DiffMeansProbe, "logistic": LogisticProbe}


def space_name(key: SpaceKey) -> str:
    """File-friendly name of one (depth, k) hub, e.g. "d0.5_k256"."""
    return f"d{key[0]:g}_k{key[1]}"


def candidate_layers(num_layers: int, stride: int) -> list[int]:
    """Blocks the hub may read from: every `stride`-th block, ending at the last one."""
    return list(range(num_layers - 1, -1, -stride))[::-1]


def relative_depth(layer: int, num_layers: int) -> float:
    """Depth of a block as a fraction of the model, in (0, 1]."""
    return (layer + 1) / num_layers


@dataclass
class HubModel:
    spec: ModelSpec
    num_layers: int
    seen: bool  # True if the model was used to fit the hub, False if it was registered afterwards
    layers: dict[SpaceKey, int] = field(default_factory=dict)  # the block it is read at, per hub
    alignment_error: dict[SpaceKey, float] = field(default_factory=dict)  # held-out anchors vs. the seen consensus


@dataclass
class HubProbe:
    name: str
    space: SpaceKey
    kind: str
    weight: Float[Tensor, "k"]
    bias: float
    trained_on: list[str]
    val_auroc: float
    selection: list[dict[str, Any]]  # one row per (depth, k) candidate and model
    transfer: list[dict[str, Any]] = field(default_factory=list)  # one row per held-out training model

    def score(self, x: Float[Tensor, "m k"]) -> Float[Tensor, "m"]:
        """Higher means more likely positive; `x` is in this probe's hub coordinates."""
        return x @ self.weight + self.bias


def linear_form(probe: Probe) -> tuple[Float[Tensor, "k"], float]:
    """Any fitted binary probe as score = x @ weight + bias, so it can be stored as plain tensors."""
    if isinstance(probe, LogisticProbe):
        # the logistic probe standardizes x first; fold the standardization into the weight and bias
        mean, scale = probe.scaler.mean_, probe.scaler.scale_
        coef, intercept = probe.model.coef_[0], probe.model.intercept_[0]
        return probe.direction, float(intercept - (mean / scale) @ coef)
    return probe.direction, float(-(probe.midpoint @ probe.direction))


@dataclass
class CloudAxes:
    center: Float[Tensor, "k"]
    basis: Float[Tensor, "k 3"]
    shown: float  # share of the consensus's variance the three axes hold

    @classmethod
    def from_consensus(cls, consensus: Float[Tensor, "v k"]) -> "CloudAxes":
        """The consensus's mean and its top three principal directions."""
        center = consensus.mean(0)
        _, s, vh = torch.linalg.svd(consensus - center, full_matrices=False)
        return cls(center, vh[:3].T.contiguous(), float((s[:3] ** 2).sum() / (s**2).sum()))

    def project(self, x: Float[Tensor, "m k"]) -> Float[Tensor, "m 3"]:
        """Hub coordinates as 3-D points on these axes."""
        return (x - self.center) @ self.basis

    def state_dict(self) -> dict[str, Any]:
        return {"center": self.center, "basis": self.basis, "shown": self.shown}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "CloudAxes":
        return cls(state["center"], state["basis"], float(state["shown"]))


class UniversalHub:
    def __init__(
        self,
        depths: list[float],
        ks: list[int],
        fit_ids: list[str],
        val_ids: list[str],
        layer_stride: int = 2,
        unseen_window: float = 1.0,
    ):
        """A set of shared spaces, one per (relative depth, k), that models are mapped into and probes live in.

        `fit_ids` are the anchor prompts each space is fit on; `val_ids` are held-out anchors used to choose a newly
        registered model's layer and to measure how well any model lines up with the hub. Neither needs labels.
        """
        self.depths = sorted(depths)
        self.ks = sorted(ks)
        self.fit_ids = fit_ids
        self.val_ids = val_ids
        self.layer_stride = layer_stride
        self.unseen_window = unseen_window
        self.models: dict[str, HubModel] = {}
        self.spaces: dict[SpaceKey, SharedSpace] = {}
        self.val_consensus: dict[SpaceKey, Float[Tensor, "v k"]] = {}
        self.reducers: dict[str, dict[int, PCAReducer]] = {}  # per model and layer, at the largest k
        self.probes: dict[str, HubProbe] = {}
        # a 3-D picture of each space for the GUI: axes from the held-out consensus, and each model's held-out anchors
        self.cloud_axes: dict[SpaceKey, CloudAxes] = {}
        self.cloud: dict[str, dict[SpaceKey, Float[Tensor, "v 3"]]] = {}

    @property
    def keys(self) -> list[SpaceKey]:
        """Every (depth, k), shallow and small first (the order ties are broken in)."""
        return [(depth, k) for depth in self.depths for k in self.ks]

    @property
    def seen(self) -> list[str]:
        """Models the hub was fit on."""
        return [name for name, model in self.models.items() if model.seen]

    def nearest_layer(self, num_layers: int, depth: float) -> int:
        """The candidate block closest to a relative depth."""
        layers = candidate_layers(num_layers, self.layer_stride)
        return min(layers, key=lambda layer: abs(relative_depth(layer, num_layers) - depth))

    def window_layers(self, num_layers: int, depth: float) -> list[int]:
        """Candidate blocks within `depth ± unseen_window` (at least the nearest one)."""
        layers = candidate_layers(num_layers, self.layer_stride)
        window = [layer for layer in layers if abs(relative_depth(layer, num_layers) - depth) <= self.unseen_window]
        return window or [self.nearest_layer(num_layers, depth)]

    def seen_layers(self, num_layers: int) -> list[int]:
        """Blocks a model needs anchor activations at to help fit the hub."""
        return sorted({self.nearest_layer(num_layers, depth) for depth in self.depths})

    def unseen_layers(self, num_layers: int) -> list[int]:
        """Blocks a model needs anchor activations at to be registered into a fitted hub."""
        return sorted({layer for depth in self.depths for layer in self.window_layers(num_layers, depth)})

    def model_layers(self, name: str, keys: list[SpaceKey] | None = None) -> list[int]:
        """Blocks a registered model is read at, over the given hubs (default: all), e.g. to cache prompt states."""
        layers = self.models[name].layers
        return sorted({layers[key] for key in (keys or self.keys)})

    def fit(self, specs: list[ModelSpec], anchors: dict[str, CachedActivations]) -> "UniversalHub":
        """Fit one shared space per (depth, k) on the seen models' anchors, each model read at its nearest block."""
        if len(specs) < 2:
            raise ValueError("a hub needs at least two seen models")
        k_max = max(self.ks)
        self.models = {s.name: HubModel(s, anchors[s.name].num_layers, seen=True) for s in specs}
        self.reducers = {s.name: {} for s in specs}
        for depth in self.depths:
            layers = {n: self.nearest_layer(m.num_layers, depth) for n, m in self.models.items()}
            fit = {n: anchors[n].select(self.fit_ids, layer) for n, layer in layers.items()}
            val = {n: anchors[n].select(self.val_ids, layer) for n, layer in layers.items()}
            for n, layer in layers.items():
                self.reducers[n][layer] = PCAReducer(k_max).fit(fit[n])
            reducers = {n: self.reducers[n][layer] for n, layer in layers.items()}
            for k in self.ks:
                key = (depth, k)
                space = SharedSpace(k).fit(fit, reducers)
                self.spaces[key] = space
                self.val_consensus[key] = space.consensus(val)
                for n, model in self.models.items():
                    model.layers[key] = layers[n]
                    self.place_in_cloud(n, key, val[n])
                    # a seen model's error against the other seen models: the reference for registered models
                    others = space.consensus({o: val[o] for o in self.models if o != n})
                    model.alignment_error[key] = space.alignment_error(n, val[n], others)
            print(f"hub fit at depth {depth}: layers {layers}")
        return self

    def register_model(self, spec: ModelSpec, anchors: CachedActivations) -> "UniversalHub":
        """Map a new model into every fitted space without labels and without refitting the hub.

        For each (depth, k), try the model's blocks near that depth: fit its PCA and a Procrustes map on the fit
        anchors, and keep the block whose held-out anchors land closest to the seen models' consensus.
        """
        if spec.name in self.models and self.models[spec.name].seen:
            raise ValueError(f"{spec.name} was used to fit the hub; it is already in it")
        model = HubModel(spec, anchors.num_layers, seen=False)
        self.models[spec.name] = model
        self.reducers[spec.name] = {}
        k_max = max(self.ks)
        for depth in self.depths:
            window = self.window_layers(model.num_layers, depth)
            fit = {layer: anchors.select(self.fit_ids, layer) for layer in window}
            val = {layer: anchors.select(self.val_ids, layer) for layer in window}
            reducers = {layer: PCAReducer(k_max).fit(fit[layer]) for layer in window}
            for k in self.ks:
                key, space = (depth, k), self.spaces[(depth, k)]
                errors = {}
                for layer in window:
                    space.register(spec.name, fit[layer], reducer=reducers[layer])
                    errors[layer] = space.alignment_error(spec.name, val[layer], self.val_consensus[key])
                best = min(errors, key=errors.get)
                space.register(spec.name, fit[best], reducer=reducers[best])
                self.place_in_cloud(spec.name, key, val[best])
                model.layers[key], model.alignment_error[key] = best, errors[best]
                self.reducers[spec.name][best] = reducers[best]
        return self

    def to_hub(self, name: str, key: SpaceKey, states: CachedActivations, ids: list[str]) -> Float[Tensor, "m k"]:
        """A model's activations on some prompts, mapped into one hub's coordinates."""
        layer = self.models[name].layers[key]
        return self.spaces[key].to_hub(name, states.select(ids, layer))

    def axes(self, key: SpaceKey) -> "CloudAxes":
        """The fixed 3-D axes of one space's picture, made from its held-out consensus on first use."""
        if key not in self.cloud_axes:
            self.cloud_axes[key] = CloudAxes.from_consensus(self.val_consensus[key])
        return self.cloud_axes[key]

    def place_in_cloud(self, name: str, key: SpaceKey, val_states: Float[Tensor, "v d"]) -> None:
        """Record where a mapped model puts the held-out anchors in one space's 3-D picture."""
        self.cloud.setdefault(name, {})[key] = self.axes(key).project(self.spaces[key].to_hub(name, val_states))

    def place_all_in_cloud(self, anchors: dict[str, CachedActivations]) -> None:
        """Fill in the picture for hubs saved before it existed, from each model's cached anchor activations."""
        for name, states in anchors.items():
            for key in self.keys:
                self.place_in_cloud(name, key, states.select(self.val_ids, self.models[name].layers[key]))

    def register_probe(
        self,
        name: str,
        states: dict[str, CachedActivations],
        labels: dict[str, dict[str, int]],
        train_ids: list[str],
        val_ids: list[str],
        kind: str = "diff_means",
    ) -> HubProbe:
        """Train a probe in the hub on several models' labeled prompts (see `fit_probe`) and store it under `name`."""
        self.probes[name] = self.fit_probe(name, states, labels, train_ids, val_ids, kind)
        return self.probes[name]

    def fit_probe(
        self,
        name: str,
        states: dict[str, CachedActivations],
        labels: dict[str, dict[str, int]],
        train_ids: list[str],
        val_ids: list[str],
        kind: str = "diff_means",
    ) -> HubProbe:
        """Train a probe in the hub on several models' labeled prompts, without storing it.

        At every (depth, k), one probe is fit on the models' pooled `train_ids` in hub coordinates and scored on
        their pooled `val_ids`. The (depth, k) with the best pooled val AUROC wins (ties keep the shallower, smaller
        one), and that probe is kept. `labels` maps each training model to its {prompt id: 0/1}; prompts a model has
        no label for are left out for that model.
        """
        models = list(labels)
        missing = [m for m in models if m not in self.models]
        if missing:
            raise ValueError(f"not in the hub: {missing}")
        train = {m: [i for i in train_ids if i in labels[m]] for m in models}
        val = {m: [i for i in val_ids if i in labels[m]] for m in models}
        y_train = torch.cat([torch.tensor([labels[m][i] for i in train[m]]) for m in models])
        y_val = {m: torch.tensor([labels[m][i] for i in val[m]], dtype=torch.long) for m in models}
        if len(y_train.unique()) < 2 or len(torch.cat(list(y_val.values())).unique()) < 2:
            raise ValueError("train and val must each contain both classes")

        candidates, grid = [], []
        for key in self.keys:
            x_train = torch.cat([self.to_hub(m, key, states[m], train[m]) for m in models])
            probe = PROBE_KINDS[kind]().fit(x_train, y_train)
            scores = {m: probe.score(self.to_hub(m, key, states[m], val[m])) for m in models}
            pooled = auroc(torch.cat(list(scores.values())), torch.cat(list(y_val.values())))
            base = {"depth": key[0], "k": key[1], "kind": kind}
            grid.append({**base, "model": "pooled", "val_auroc": pooled})
            grid += [{**base, "model": m, "val_auroc": auroc(scores[m], y_val[m])} for m in models]
            candidates.append((key, pooled, probe))

        best_key, best_auroc, best_probe = candidates[0]
        for key, score, probe in candidates:
            if score > best_auroc:  # NaN never wins
                best_key, best_auroc, best_probe = key, score, probe
        weight, bias = linear_form(best_probe)
        grid = [{**row, "selected": (row["depth"], row["k"]) == best_key} for row in grid]
        return HubProbe(name, best_key, kind, weight, bias, models, best_auroc, grid)

    def score(self, probe: str, model: str, states: CachedActivations, ids: list[str]) -> Float[Tensor, "m"]:
        """A registered probe's scores for a registered model's activations on some prompts."""
        hub_probe = self.probes[probe]
        return hub_probe.score(self.to_hub(model, hub_probe.space, states, ids))

    def save(self, directory: str | Path) -> None:
        """Write the hub as plain tensors and JSON: hub.json, spaces.pt, models/<name>.pt, probes/<name>.{json,pt}."""
        directory = Path(directory)
        (directory / "models").mkdir(parents=True, exist_ok=True)
        (directory / "probes").mkdir(exist_ok=True)
        config = {
            "depths": self.depths,
            "ks": self.ks,
            "layer_stride": self.layer_stride,
            "unseen_window": self.unseen_window,
            "fit_ids": self.fit_ids,
            "val_ids": self.val_ids,
            "models": {
                name: {
                    "spec": asdict(model.spec),
                    "num_layers": model.num_layers,
                    "seen": model.seen,
                    "layers": {space_name(key): layer for key, layer in model.layers.items()},
                    "alignment_error": {space_name(key): e for key, e in model.alignment_error.items()},
                }
                for name, model in self.models.items()
            },
            "probes": sorted(self.probes),
        }
        (directory / "hub.json").write_text(json.dumps(config, indent=1))
        spaces = {
            space_name(key): {"k": space.k, "mean": space.mean, "val_consensus": self.val_consensus[key]}
            for key, space in self.spaces.items()
        }
        torch.save(spaces, directory / "spaces.pt")
        for name in self.models:
            state = {
                "reducers": {layer: r.state_dict() for layer, r in self.reducers[name].items()},
                "maps": {space_name(key): space.maps[name].state_dict() for key, space in self.spaces.items()},
            }
            torch.save(state, directory / "models" / f"{name}.pt")
        if self.cloud:
            cloud = {
                "val_ids": self.val_ids,
                "axes": {space_name(key): axes.state_dict() for key, axes in self.cloud_axes.items()},
                "consensus": {
                    space_name(key): axes.project(self.val_consensus[key]) for key, axes in self.cloud_axes.items()
                },
                "models": {name: {space_name(k): x for k, x in places.items()} for name, places in self.cloud.items()},
            }
            torch.save(cloud, directory / "cloud.pt")
        for name, probe in self.probes.items():
            meta = {k: v for k, v in asdict(probe).items() if k not in ("weight", "bias")}
            (directory / "probes" / f"{name}.json").write_text(json.dumps(meta, indent=1))
            torch.save({"weight": probe.weight, "bias": probe.bias}, directory / "probes" / f"{name}.pt")

    @classmethod
    def load(cls, directory: str | Path) -> "UniversalHub":
        """Read a hub written by `save`. Only tensors and JSON are loaded, so a shared hub cannot run code."""
        directory = Path(directory)
        config = json.loads((directory / "hub.json").read_text())
        hub = cls(
            config["depths"],
            config["ks"],
            config["fit_ids"],
            config["val_ids"],
            config["layer_stride"],
            config["unseen_window"],
        )
        names = {space_name(key): key for key in hub.keys}
        for name, state in torch.load(directory / "spaces.pt", weights_only=True).items():
            space = SharedSpace(state["k"])
            space.mean = state["mean"]
            hub.spaces[names[name]] = space
            hub.val_consensus[names[name]] = state["val_consensus"]
        for name, meta in config["models"].items():
            model = HubModel(
                ModelSpec(**meta["spec"]),
                meta["num_layers"],
                meta["seen"],
                {names[s]: layer for s, layer in meta["layers"].items()},
                {names[s]: e for s, e in meta["alignment_error"].items()},
            )
            hub.models[name] = model
            state = torch.load(directory / "models" / f"{name}.pt", weights_only=True)
            hub.reducers[name] = {int(l): PCAReducer.from_state_dict(r) for l, r in state["reducers"].items()}
            for key, space in hub.spaces.items():
                space.reducers[name] = hub.reducers[name][model.layers[key]].truncated(space.k)
                space.maps[name] = ProcrustesMap.from_state_dict(state["maps"][space_name(key)])
        if (directory / "cloud.pt").exists():
            cloud = torch.load(directory / "cloud.pt", weights_only=True)
            hub.cloud_axes = {names[s]: CloudAxes.from_state_dict(a) for s, a in cloud["axes"].items()}
            hub.cloud = {m: {names[s]: x for s, x in places.items()} for m, places in cloud["models"].items()}
        for name in config["probes"]:
            meta = json.loads((directory / "probes" / f"{name}.json").read_text())
            tensors = torch.load(directory / "probes" / f"{name}.pt", weights_only=True)
            meta["space"] = tuple(meta["space"])
            hub.probes[name] = HubProbe(**meta, weight=tensors["weight"], bias=float(tensors["bias"]))
        return hub

    def summary(self) -> str:
        """A readable overview of the hub's models and probes, with a note on how to read each number."""
        width = max(map(len, [*self.models, *self.probes]), default=0)
        seen_median = median([e for m in self.seen for e in self.models[m].alignment_error.values()])
        lines = [
            (
                f"HUB: {len(self.keys)} spaces (depths {self.depths} x ks {self.ks}), fit on {len(self.fit_ids)} "
                f"anchor prompts; {len(self.val_ids)} held-out anchors are used for the checks below."
            ),
            "",
            "MODELS: alignment error, median over all spaces",
            "  How far a model's held-out anchors land from where the other models put the same prompts, relative to",
            "  their spread. 0 = perfect match; about 1.4 = a random map. Seen models (fit the hub) are compared with",
            "  the other seen models; registered models (added later, no labels) with all seen models. A registered",
            "  model well above the seen models lines up worse, so expect its probes to transfer less well.",
        ]
        for name, model in self.models.items():
            error = median(list(model.alignment_error.values()))
            note = "" if model.seen else f"  ({error / seen_median:.2f}x the seen models' median)"
            role = "seen" if model.seen else "registered"
            lines.append(f"  {name:<{width}}  {role:<10}  {error:.3f}{note}   [{model.spec.hf_id}]")
        if not self.probes:
            return "\n".join(lines)
        lines += [
            "",
            "PROBES: where each lives, and its val AUROC",
            "  Val AUROC is on the training models' own val prompts (it chose the depth and k), so it says the probe",
            "  works where it was trained, not that it transfers. 'transfer' is leave-one-model-out: AUROC on each",
            "  training model's val prompts when that model is left out of training and of choosing depth and k. The",
            "  left-out model still helped fit the hub, so it is an optimistic guess for a new model; for a measured",
            "  number, run `evaluate` with labels on a registered model.",
            "  'error here' is each registered model's alignment error in the probe's own space; it matters more",
            "  than the median above, since that is the only space the probe reads.",
        ]
        for name, probe in self.probes.items():
            registered = [m for m in self.models if not self.models[m].seen]
            seen = [self.models[m].alignment_error[probe.space] for m in self.seen]
            errors = ", ".join(f"{m} {self.models[m].alignment_error[probe.space]:.3f}" for m in registered)
            lines.append(
                f"  {name:<{width}}  {probe.kind}, depth {probe.space[0]}, k {probe.space[1]}, "
                f"val AUROC {probe.val_auroc:.3f}, trained on {', '.join(probe.trained_on)}"
            )
            if probe.transfer:
                folds = ", ".join(f"{row['held_out']} {row['auroc']:.3f}" for row in probe.transfer)
                lines.append(f"  {'':<{width}}  transfer: {folds}")
            if registered:
                lines.append(f"  {'':<{width}}  error here: {errors} (seen models {min(seen):.3f}-{max(seen):.3f})")
        return "\n".join(lines)


def median(values: list[float]) -> float:
    """Middle value (upper middle for an even count); NaN when empty."""
    return sorted(values)[len(values) // 2] if values else float("nan")


def labels_tensor(labels: dict[str, int], ids: list[str]) -> Int[Tensor, "m"]:
    """Labels for these ids, in order."""
    return torch.tensor([labels[i] for i in ids], dtype=torch.long)
