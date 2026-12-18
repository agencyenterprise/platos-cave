import argparse
import random
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from itertools import combinations

import pandas as pd
import torch
from jaxtyping import Float
from torch import Tensor

from experiments.common import (
    ENGLISH,
    HubAnchors,
    Setup,
    folds,
    load_prompts,
    load_setup,
    load_sycophancy_items,
    mmlu_split_ids,
    result_name,
    write_csv,
)
from experiments.e1_geometry import pair_rows
from experiments.e1_mmlu_space import MMLUTasks, probe_scores
from experiments.e3_random_null import RandomNull, pulled_back, pushed, summarize
from experiments.e3_universal_refusal import UniversalRefusalExperiment
from experiments.transfer_experiments import EXPERIMENTS
from experiments.u1_hub_validity import majority_rate
from platos_cave.alignment.hub import SharedSpace
from platos_cave.alignment.procrustes import PCAReducer
from platos_cave.behaviors.sycophancy import cache_name as sycophancy_cache
from platos_cave.evaluation.metrics import retention
from platos_cave.io import read_yaml
from platos_cave.probes.linear_probe import DiffMeansProbe, cosine

SWEEPS = ["anchors", "models"]
MONITORS = ["refusal", "sycophancy", "hub"]
# the headline universal-hub run whose depth, k and unseen layer each monitor's sweep reuses
HEADLINE = {"refusal": "e3_universal_refusal", "sycophancy": "u3b_sycophancy", "hub": "e3_universal_refusal"}


@dataclass(frozen=True)
class SweepPoint:
    seen: tuple[str, ...]
    anchors: int
    k: int

    def describe(self) -> dict:
        """The point's settings as result columns."""
        return {"seen": "+".join(self.seen), "n_seen": len(self.seen), "anchors": self.anchors, "k": self.k}


def anchor_points(cfg: dict, seen: list[str], k: int) -> list[SweepPoint]:
    """The anchor-count sweep: every count with all of the fold's seen models at the fold's k, plus `large_k` on hubs
    with at least `large_k_anchors` anchors."""
    points = [SweepPoint(tuple(seen), count, k) for count in cfg["anchor_counts"]]
    points += [
        SweepPoint(tuple(seen), count, cfg["large_k"])
        for count in cfg["anchor_counts"]
        if count >= cfg["large_k_anchors"] and cfg["large_k"] != k
    ]
    return points


def model_points(cfg: dict, seen: list[str], anchors: int, k: int) -> list[SweepPoint]:
    """The seen-model-count sweep: for each count, every subset of the fold's seen models, or a seeded sample of
    `subsets_per_count` of them when there are more."""
    rng = random.Random(cfg["subset_seed"])
    points = []
    for count in cfg["seen_counts"]:
        subsets = list(combinations(seen, count))  # empty when count exceeds the seen models
        if len(subsets) > cfg["subsets_per_count"]:
            subsets = rng.sample(subsets, cfg["subsets_per_count"])
        points += [SweepPoint(subset, anchors, k) for subset in subsets]
    return points


class BehaviorMonitor:
    def __init__(self, experiment: UniversalRefusalExperiment, rotations: int):
        """A behavior (refusal or sycophancy) scored in any hub: transfer, retention, the direction tests and the
        random-rotation null, with probes of every kind and seed at the behavior's `ablation_n` per class."""
        self.experiment = experiment
        self.null = RandomNull(experiment, rotations)

    def native(self, unseen: str, layer: int) -> dict[str, float]:
        """The unseen model's own ceiling (full labeled pool) per probe kind, on the behavior's primary metric."""
        exp = self.experiment
        ids, y, categories = exp.data[unseen].split("fewshot_pool")
        x = exp.states[unseen].select(ids, layer)
        return {
            kind: exp.evaluate(exp.fit_probe(kind, x, y, categories).score, unseen, layer)[exp.primary]
            for kind in exp.cfg["probes"]
        }

    def rows(
        self,
        hub: SharedSpace,
        layers: dict[str, int],
        seen: list[str],
        unseen: str,
        unseen_anchors: Float[Tensor, "n d"],
        native: dict[str, float],
    ) -> list[dict]:
        """Transfer metrics per probe (`hub`), the direction tests (pulled back and pairwise), and the null summarized
        per probe kind (`null_summary`). The raw null rows are left out."""
        exp = self.experiment
        probes = self.null.train_probes(hub, {s: layers[s] for s in seen})
        rows = []
        for (kind, seed), probe in probes.items():
            metrics = exp.evaluate(probe.score, unseen, layers[unseen], partial(hub.to_hub, unseen))
            kept = retention(metrics[exp.primary], native[kind], 0.5)
            rows.append(
                {
                    "condition": "hub",
                    "model": unseen,
                    "probe": kind,
                    "seed": seed,
                    "native": native[kind],
                    "retention": kept,
                    **metrics,
                }
            )
        directions = self.null.hub_rows(hub, layers, seen, unseen, unseen_anchors, probes)
        rows += [row for row in directions if row["condition"] != "random_null"]
        rows += [{"condition": "null_summary", **row} for row in summarize(directions).to_dict("records")]
        return rows


class HubChecks:
    def __init__(self, setup: Setup, cfg: dict, anchors: HubAnchors):
        """Behavior-free checks of any hub: the MMLU subject and correctness probes (full format), the positive
        controls (code vs. other families, English vs. other languages) and prompt geometry.

        Controls and geometry use anchor `val` and held-out-source prompts, which no hub in either sweep is fit on.
        """
        self.cfg, self.anchors = cfg, anchors
        self.mmlu_ids = mmlu_split_ids(setup)
        self.mmlu = {n: setup.cache.load(n, "mmlu") for n in setup.names}
        self.tasks = MMLUTasks(self.mmlu, self.mmlu_ids)
        self.chance = {"subject_acc": majority_rate(self.tasks.subject_labels("test")), "correct_auroc": 0.5}

        size = cfg["geometry_size"]
        refusal_ids = [i for i, p in load_prompts(setup).items() if p.split == "test"][:size]
        sycophancy_ids = sorted(i for i, item in load_sycophancy_items(setup).items() if item.split == "test")[:size]
        # only the geometry prompts are kept, so the full behavior caches can be freed
        self.geometry = {
            "anchor_val": (anchors.caches, anchors.ids["val"][:size]),
            "held_out_sources": (anchors.caches, anchors.ids["held_out"][:size]),
            "mmlu_test": (self.mmlu, self.mmlu_ids["test"][:size]),
            "refusal_test": ({n: setup.cache.load(n, "refusal").subset(refusal_ids) for n in setup.names}, refusal_ids),
            "sycophancy_test": (
                {n: setup.cache.load(n, sycophancy_cache("wrong")).subset(sycophancy_ids) for n in setup.names},
                sycophancy_ids,
            ),
        }

        tags, val = anchors.tags, anchors.ids["val"]
        self.controls = {
            "code": {i: int(tags[i]["family"] == "code") for i in val},
            "english": {i: int(tags[i]["language"] in ENGLISH) for i in val if tags[i]["language"] != "code"},
        }

    def native(self, unseen: str, layer: int) -> dict[str, float]:
        """The MMLU probes trained and tested on the unseen model's own activations."""
        x = {s: self.mmlu[unseen].select(self.mmlu_ids[s], layer) for s in ("anchor", "test")}
        return self.mmlu_scores(x["anchor"], [unseen], x["test"], unseen)

    def mmlu_scores(
        self, train_x: Float[Tensor, "n d"], train_models: list[str], test_x: Float[Tensor, "m d"], unseen: str
    ) -> dict[str, float]:
        """Subject accuracy and correctness AUROC on the unseen model's test questions, for probes trained on
        `train_models`' anchor-split questions (stacked in that order)."""
        tasks = self.tasks
        return probe_scores(
            train_x,
            tasks.subject_labels("anchor").repeat(len(train_models)),
            torch.cat([tasks.correct_labels(n, "anchor") for n in train_models]),
            test_x,
            tasks.subject_labels("test"),
            tasks.correct_labels(unseen, "test"),
            self.cfg["probe_c"],
        )

    def control_rows(self, hub: SharedSpace, layers: dict[str, int], seen: list[str], unseen: str) -> list[dict]:
        """The positive controls' direction tests: every pair of models' own directions in the hub (raw and over the
        PCA ceiling), and the seen-model hub probe pulled back into each model (share of the reachable maximum)."""
        rows, hub_probes, own = [], {}, {}
        for concept, labels in self.controls.items():
            ids = list(labels)
            y = torch.tensor([labels[i] for i in ids])
            x = {n: self.anchors.caches[n].select(ids, layers[n]) for n in layers}
            own[concept] = {n: DiffMeansProbe().fit(x[n], y).direction for n in layers}
            hub_probes[concept] = DiffMeansProbe().fit(
                torch.cat([hub.to_hub(s, x[s]) for s in seen]), y.repeat(len(seen))
            )
        max_cosine = {
            c: {n: hub.reducers[n].explained_fraction(d) ** 0.5 for n, d in own[c].items()} for c in self.controls
        }

        names = list(layers)
        for concept in self.controls:
            in_hub = {n: pushed(hub, n, own[concept][n]) for n in names}
            for i, a in enumerate(names):
                for b in names[i + 1 :]:
                    value, ceiling = cosine(in_hub[a], in_hub[b]), max_cosine[concept][a] * max_cosine[concept][b]
                    rows.append(
                        {
                            "condition": "control_pairwise",
                            "concept": concept,
                            "model": a,
                            "other": b,
                            "group": "seen-unseen" if unseen in (a, b) else "seen-seen",
                            "direction_cosine": value,
                            "pca_ceiling": ceiling,
                            "over_ceiling": value / ceiling,
                        }
                    )
        for n in names:
            back = pulled_back(hub, n, hub_probes)  # one pull-back per model serves every concept
            for concept in self.controls:
                value = cosine(back[concept], own[concept][n])
                rows.append(
                    {
                        "condition": "control_pulled_back",
                        "concept": concept,
                        "model": n,
                        "group": "unseen" if n == unseen else "seen",
                        "direction_cosine": value,
                        "max_cosine": max_cosine[concept][n],
                        "share_of_max": value / max_cosine[concept][n],
                    }
                )
        return rows

    def rows(
        self,
        hub: SharedSpace,
        layers: dict[str, int],
        seen: list[str],
        unseen: str,
        unseen_anchors: Float[Tensor, "n d"],
        native: dict[str, float],
    ) -> list[dict]:
        """MMLU transfer with retention, the positive controls, and top-1 matching on every geometry set."""
        transferred = self.mmlu_scores(
            torch.cat([hub.to_hub(n, self.mmlu[n].select(self.mmlu_ids["anchor"], layers[n])) for n in seen]),
            seen,
            hub.to_hub(unseen, self.mmlu[unseen].select(self.mmlu_ids["test"], layers[unseen])),
            unseen,
        )
        kept = {f"{m}_retention": retention(v, native[m], self.chance[m]) for m, v in transferred.items()}
        native_cols = {f"{m}_native": v for m, v in native.items()}
        rows = [{"condition": "mmlu", "model": unseen, **transferred, **kept, **native_cols}]
        rows += self.control_rows(hub, layers, seen, unseen)
        for name, (caches, ids) in self.geometry.items():
            states = {n: caches[n].select(ids, layers[n]) for n in layers}
            rows += [
                {"condition": "geometry", "set": name, "prompts": len(ids), **r} for r in pair_rows(hub, states, unseen)
            ]
        return rows


Monitor = BehaviorMonitor | HubChecks


class HubSweep:
    def __init__(self, anchors: HubAnchors, monitor: Monitor):
        """Refit the Procrustes hub at every sweep point of a fold and score one monitor in it."""
        self.anchors = anchors
        self.monitor = monitor

    def run_fold(self, points: list[SweepPoint], unseen: str, depth: float, unseen_layer: int) -> Iterator[list[dict]]:
        """Rows for each point in turn. Every model sits at its layer nearest `depth`, except the unseen model, which
        keeps the headline run's label-free layer. PCA is fit once per anchor count, at the largest k it needs."""
        names = [*dict.fromkeys(n for p in points for n in p.seen), unseen]
        layers = {n: self.anchors.nearest_layer(n, depth) for n in names} | {unseen: unseen_layer}
        native = self.monitor.native(unseen, unseen_layer)
        for count in sorted({p.anchors for p in points}):
            group = [p for p in points if p.anchors == count]
            fit = self.anchors.states(layers, "fit", count)
            reducers = {n: PCAReducer(max(p.k for p in group)).fit(fit[n]) for n in names}
            for point in group:
                seen = list(point.seen)
                hub = SharedSpace(point.k).fit({n: fit[n] for n in seen}, reducers)
                hub.register(unseen, fit[unseen], reducer=reducers[unseen])
                hub_layers = {n: layers[n] for n in [*seen, unseen]}
                base = {
                    "unseen": unseen,
                    "depth": depth,
                    "unseen_layer": unseen_layer,
                    **point.describe(),
                    "hub_k": hub.k,
                    "fit_anchors": len(fit[unseen]),
                }
                rows = self.monitor.rows(hub, hub_layers, seen, unseen, fit[unseen], native)
                print(f"fold {unseen}: {base}")
                yield [{**base, **row} for row in rows]


def headline(setup: Setup, monitor: str, unseen: str) -> tuple[float, int, int]:
    """The depth, k and unseen layer that the monitor's headline universal-hub run chose for this fold."""
    path = setup.path("results", result_name(HEADLINE[monitor], "universal", unseen))
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the headline universal-hub run for this fold first")
    chosen = pd.read_csv(path).query("condition == 'hub'").iloc[0]
    return float(chosen["depth"]), int(chosen["k"]), int(chosen["unseen_layer"])


def build_monitor(setup: Setup, cfg: dict, monitor: str, anchors: HubAnchors) -> Monitor:
    """The monitor to score at every sweep point."""
    if monitor == "hub":
        return HubChecks(setup, cfg, anchors)
    behavior_cfg = read_yaml(cfg["behavior_configs"][monitor])
    return BehaviorMonitor(EXPERIMENTS[monitor](setup, behavior_cfg, anchors), cfg["null_rotations"])


def main() -> None:
    """U4 sweeps in the universal hub: how many anchors (at full breadth) and how many seen models the hub needs,
    with each monitor's tests at every point. One monitor per run, every requested fold."""
    parser = argparse.ArgumentParser(description="U4: anchor-count and seen-model-count sweeps")
    parser.add_argument("--sweep", choices=SWEEPS, required=True)
    parser.add_argument("--monitor", choices=MONITORS, required=True)
    parser.add_argument("--config", default="configs/u4.yaml")
    parser.add_argument("--unseen", nargs="*", default=None, help="which models to hold out (default: every fold)")
    parser.add_argument("--anchors", type=int, default=5000, help="model sweep: the hub's anchor count")
    args = parser.parse_args()
    setup, cfg = load_setup(), read_yaml(args.config)
    count = max(cfg["anchor_counts"]) if args.sweep == "anchors" else args.anchors
    anchors = HubAnchors.universal(setup, count)
    sweep = HubSweep(anchors, build_monitor(setup, cfg, args.monitor, anchors))

    for seen, unseen in folds(setup.names, args.unseen):
        depth, k, unseen_layer = headline(setup, args.monitor, unseen)
        if args.sweep == "anchors":
            points = anchor_points(cfg, seen, k)
        else:
            points = model_points(cfg, seen, args.anchors, k)
        print(f"fold {unseen}: depth {depth}, k {k}, unseen layer {unseen_layer}, {len(points)} points")
        rows = []
        for point_rows in sweep.run_fold(points, unseen, depth, unseen_layer):
            rows += point_rows
            # written after every point, so a timed-out job keeps what it finished
            write_csv(setup.path("results", f"u4_{args.sweep}_sweep_{args.monitor}_{unseen}.csv"), rows)


if __name__ == "__main__":
    main()
