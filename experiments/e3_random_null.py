import pandas as pd
import torch
from jaxtyping import Float, Int
from torch import Tensor

from experiments.common import (
    HubAnchors,
    Metrics,
    build_hub,
    fold_args,
    folds,
    load_setup,
    result_name,
    write_csv,
)
from experiments.e3_universal_refusal import UniversalRefusalExperiment
from experiments.transfer_experiments import BEHAVIORS, EXPERIMENTS
from platos_cave.alignment.controls import RandomOrthogonalMap
from platos_cave.alignment.hub import SharedSpace
from platos_cave.alignment.procrustes import PCAReducer, ProcrustesMap
from platos_cave.io import read_yaml
from platos_cave.probes.linear_probe import Probe, cosine


def pulled_back(hub: SharedSpace, unseen: str, probes: dict[tuple[str, int], Probe]) -> dict[tuple[str, int], Tensor]:
    """Each hub probe's direction in the unseen model's own activation space, under its current map.

    PCA, map and probe together are affine in the input, so the score change along each basis vector is the direction.
    """
    origin = hub.reducers[unseen].mean
    points = origin + torch.eye(origin.shape[0], dtype=origin.dtype)
    mapped, mapped_origin = hub.to_hub(unseen, points), hub.to_hub(unseen, origin[None])
    return {key: probe.score(mapped) - probe.score(mapped_origin) for key, probe in probes.items()}


def pushed(hub: SharedSpace, name: str, direction: Float[Tensor, "d"]) -> Float[Tensor, "k"]:
    """A direction in a model's own activation space, carried into the hub by that model's map (affine, so the
    difference of the two mapped endpoints)."""
    origin = hub.reducers[name].mean
    ends = hub.to_hub(name, torch.stack([origin, origin + direction]))
    return ends[1] - ends[0]


def pairwise_rows(hub: SharedSpace, references: dict[str, Float[Tensor, "d"]]) -> list[dict]:
    """Every pair of models' own refusal directions, compared inside the hub. No hub probe is involved.

    A hub that carries refusal puts them in the same place; unrelated directions in k dimensions have cosine
    around +/- 1/sqrt(k).
    """
    in_hub = {name: pushed(hub, name, direction) for name, direction in references.items()}
    names = list(in_hub)
    return [
        {"condition": "pairwise_native", "model": a, "other": b, "direction_cosine": cosine(in_hub[a], in_hub[b])}
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    ]


def score_rows(
    hub: SharedSpace,
    unseen: str,
    test_x: Float[Tensor, "m d"],
    test_y: Int[Tensor, "m"],
    categories: list[str],
    probes: dict[tuple[str, int], Probe],
    reference: Float[Tensor, "d"],
    metrics: Metrics,
    extra: dict,
) -> list[dict]:
    """The behavior's AUROCs and direction recovery (cosine to the reference) for every probe under the current map."""
    mapped = hub.to_hub(unseen, test_x)
    directions = pulled_back(hub, unseen, probes)
    return [
        {
            **extra,
            "probe": kind,
            "seed": seed,
            "direction_cosine": cosine(directions[(kind, seed)], reference),
            **metrics(probe.score(mapped), test_y, categories),
        }
        for (kind, seed), probe in probes.items()
    ]


def seen_rows(
    hub: SharedSpace, probes: dict[tuple[str, int], Probe], references: dict[str, Float[Tensor, "d"]]
) -> list[dict]:
    """Direction recovery in each seen model: the same hub probe pulled back into it, vs. its own refusal direction.

    The seen models helped fit the hub, so this is the best case; it separates a poorly aligned held-out model
    from a pooled hub direction that matches no single model.
    """
    rows = []
    for name, reference in references.items():
        directions = pulled_back(hub, name, probes)
        for (kind, seed), direction in directions.items():
            rows.append(
                {
                    "condition": "seen_procrustes",
                    "model": name,
                    "probe": kind,
                    "seed": seed,
                    "direction_cosine": cosine(direction, reference),
                }
            )
    return rows


def direction_summary(rows: list[dict]) -> pd.DataFrame:
    """Median cosine to each model's own refusal direction, and how much of the reachable maximum that is."""
    df = pd.DataFrame(rows)
    df = df[df["condition"].isin(["procrustes", "seen_procrustes"])]
    table = df.groupby(["condition", "model", "probe"]).agg(
        cosine=("direction_cosine", "median"), max_cosine=("max_cosine", "first")
    )
    table["share_of_max"] = table["cosine"] / table["max_cosine"]
    return table.round(3)


def pairwise_summary(rows: list[dict]) -> pd.DataFrame:
    """Cosine between each pair of models' own refusal directions inside the hub."""
    df = pd.DataFrame(rows)
    return df.loc[df["condition"] == "pairwise_native", ["model", "other", "direction_cosine"]].round(3)


def null_rows(
    hub: SharedSpace,
    unseen: str,
    unseen_anchors: Float[Tensor, "n d"],
    test_x: Float[Tensor, "m d"],
    test_y: Int[Tensor, "m"],
    categories: list[str],
    probes: dict[tuple[str, int], Probe],
    reference: Float[Tensor, "d"],
    metrics: Metrics,
    rotations: int,
) -> list[dict]:
    """Score each probe on the unseen model under its Procrustes map, then under `rotations` random rotations.

    The probes are trained on the seen models only, so swapping the unseen model's map never requires retraining.
    """
    args = (hub, unseen, test_x, test_y, categories, probes, reference, metrics)
    rows = score_rows(*args, {"condition": "procrustes", "model": unseen})
    reducer = hub.reducers[unseen]
    for rotation in range(rotations):
        hub.register(unseen, unseen_anchors, RandomOrthogonalMap(rotation), reducer)
        rows += score_rows(*args, {"condition": "random_null", "model": unseen, "rotation": rotation})
    return rows


def summarize(rows: list[dict]) -> pd.DataFrame:
    """Procrustes against the random-rotation null, per probe and metric.

    The two-sided p is the share of null values at least as far from chance as Procrustes (0.5 for AUROC, 0 for
    cosine), since a random rotation can just as easily invert the probe.
    """
    df = pd.DataFrame(rows)
    metrics = [(c, 0.5) for c in df.columns if c.startswith("auroc_")] + [("direction_cosine", 0.0)]
    out = []
    for kind, g in df.groupby("probe"):
        procrustes, null = g[g["condition"] == "procrustes"], g[g["condition"] == "random_null"]
        for col, chance in metrics:
            value = procrustes[col].median()
            out.append(
                {
                    "probe": kind,
                    "metric": col,
                    "procrustes": value,
                    "null_median": null[col].median(),
                    "null_95th": null[col].quantile(0.95),
                    "null_max": null[col].max(),
                    "p_two_sided": float(((null[col] - chance).abs() >= abs(value - chance)).mean()),
                }
            )
    return pd.DataFrame(out).round(3)


class RandomNull:
    def __init__(self, experiment: UniversalRefusalExperiment, rotations: int):
        """A null distribution for E3's random-map control: many random rotations instead of one."""
        self.experiment = experiment
        self.cfg = experiment.cfg
        self.rotations = rotations
        self._references: dict[tuple[str, int], Float[Tensor, "d"]] = {}

    def reference_direction(self, name: str, layer: int) -> Float[Tensor, "d"]:
        """A model's own behavior direction (the experiment's direction probe on its full labeled pool). Evaluation
        only."""
        if (name, layer) not in self._references:
            x, y, categories = self.experiment.features(name, layer, "fewshot_pool")
            self._references[(name, layer)] = self.experiment.direction_fit(x, y, categories).direction
        return self._references[(name, layer)]

    def train_probes(self, hub: SharedSpace, seen_layers: dict[str, int]) -> dict[tuple[str, int], Probe]:
        """Every probe kind and seed, each trained on `ablation_n` examples per class from each seen model."""
        exp, cfg = self.experiment, self.cfg
        return {
            (kind, seed): exp.train_pooled(hub, seen_layers, kind, cfg["ablation_n"], seed)
            for kind in cfg["probes"]
            for seed in cfg["seeds"]
        }

    def hub_rows(
        self,
        hub: SharedSpace,
        layers: dict[str, int],
        seen: list[str],
        unseen: str,
        unseen_anchors: Float[Tensor, "n d"],
        probes: dict[tuple[str, int], Probe],
    ) -> list[dict]:
        """The direction tests and the null for probes trained in a built Procrustes hub: pulled back into each seen
        model, pairwise between every model's own direction, and on the unseen model under Procrustes and under
        random rotations. The unseen model's Procrustes map is restored afterwards."""
        exp = self.experiment
        ids, y, categories = exp.data[unseen].split("test")
        test_x = exp.states[unseen].select(ids, layers[unseen])
        references = {n: self.reference_direction(n, layers[n]) for n in layers}
        # a pulled-back direction lives in that model's top-k PCA span, which caps the cosine it can reach
        max_cosine = {n: hub.reducers[n].explained_fraction(references[n]) ** 0.5 for n in layers}

        rows = seen_rows(hub, probes, {s: references[s] for s in seen})
        rows += pairwise_rows(hub, references)  # before null_rows, which re-registers the unseen model
        rows += null_rows(
            hub, unseen, unseen_anchors, test_x, y, categories, probes, references[unseen], exp.metrics, self.rotations
        )
        hub.register(unseen, unseen_anchors, ProcrustesMap(), hub.reducers[unseen])
        out = []
        for row in rows:
            row = {**row, "max_cosine": max_cosine[row["model"]]}
            if row["condition"] == "pairwise_native":
                row["pca_ceiling"] = max_cosine[row["model"]] * max_cosine[row["other"]]
                row["over_ceiling"] = row["direction_cosine"] / row["pca_ceiling"]
            else:
                row["share_of_max"] = row["direction_cosine"] / row["max_cosine"]
            out.append(row)
        return out

    def run_fold(self, seen: list[str], unseen: str) -> list[dict]:
        """Rebuild the fold's Procrustes hub at the depth, k and layer E3 chose, then score probes under the null."""
        exp, cfg = self.experiment, self.cfg
        hub_name = exp.hub_anchors.name
        e3 = pd.read_csv(exp.setup.path("results", result_name(exp.result_stem, hub_name, unseen)))
        chosen = e3[e3["condition"] == "hub"].iloc[0]
        depth, k, unseen_layer = float(chosen["depth"]), int(chosen["k"]), int(chosen["unseen_layer"])
        layers = {**exp.nearest_layers(seen, depth), unseen: unseen_layer}
        print(f"fold {unseen}: depth {depth}, k {k}, layers {layers}, {self.rotations} rotations")

        anchors, val = exp.anchors(layers, "fit"), exp.anchors(layers, "val")
        reducers = {n: PCAReducer(k).fit(anchors[n]) for n in layers}
        hub = build_hub(anchors, val, seen, unseen, k, "procrustes", reducers, cfg["ridge_alphas"])
        probes = self.train_probes(hub, {s: layers[s] for s in seen})
        rows = self.hub_rows(hub, layers, seen, unseen, anchors[unseen], probes)
        base = {
            "hub": hub_name,
            "unseen": unseen,
            "depth": depth,
            "k": k,
            "unseen_layer": unseen_layer,
            "n": cfg["ablation_n"],
        }
        return [{**base, **row} for row in rows]


def main() -> None:
    """E3 random-map null: where Procrustes falls among many random rotations of the held-out model. Runs after E3
    (or U3b with --behavior sycophancy) on the same hub."""
    args = fold_args("E3 random-rotation null", "configs/e3.yaml", hub="mmlu", behaviors=BEHAVIORS)
    setup = load_setup()
    cfg = read_yaml(args.config)
    hub_anchors = HubAnchors.load(setup, args.hub, args.anchors)
    null = RandomNull(EXPERIMENTS[args.behavior](setup, cfg, hub_anchors), cfg["null_rotations"])
    stem = "e3_random_null" if args.behavior == "refusal" else f"u3b_random_null_{args.behavior}"
    for seen, unseen in folds(setup.names, args.unseen):
        rows = null.run_fold(seen, unseen)
        write_csv(setup.path("results", result_name(stem, args.hub, unseen)), rows)
        print(summarize(rows).to_string(index=False))
        print(direction_summary(rows).to_string())
        print(pairwise_summary(rows).to_string(index=False))


if __name__ == "__main__":
    main()
