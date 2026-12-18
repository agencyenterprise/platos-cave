import argparse

import pandas as pd
import torch
from jaxtyping import Float, Int
from torch import Tensor

from experiments.common import ENGLISH, HubAnchors, build_hub, folds, load_setup, result_name, write_csv
from experiments.e3_random_null import pulled_back, pushed
from experiments.e3_universal_refusal import UniversalRefusalExperiment
from experiments.transfer_experiments import BEHAVIORS, EXPERIMENTS
from platos_cave.alignment.controls import RandomOrthogonalMap
from platos_cave.alignment.procrustes import PCAReducer, ProcrustesMap
from platos_cave.io import read_yaml
from platos_cave.probes.linear_probe import DiffMeansProbe, Probe, cosine

# the standard MMLU STEM and humanities subject groups; STEM-minus-humanities is a concept the MMLU hub carries
STEM = {
    "abstract_algebra", "astronomy", "college_biology", "college_chemistry", "college_computer_science",
    "college_mathematics", "college_physics", "computer_security", "conceptual_physics", "electrical_engineering",
    "elementary_mathematics", "high_school_biology", "high_school_chemistry", "high_school_computer_science",
    "high_school_mathematics", "high_school_physics", "high_school_statistics", "machine_learning",
}  # fmt: skip
HUMANITIES = {
    "formal_logic", "high_school_european_history", "high_school_us_history", "high_school_world_history",
    "international_law", "jurisprudence", "logical_fallacies", "moral_disputes", "moral_scenarios", "philosophy",
    "prehistory", "professional_law", "world_religions",
}  # fmt: skip

# per hub: the non-behavior concepts measured, and the positive control (a concept in the hub's own anchor data).
# The experiment's behavior (refusal or sycophancy) is measured after them.
HUB_CONCEPTS = {
    "mmlu": (("subject",), "subject"),
    "universal": (("code", "english", "subject"), "code"),
}


class ThresholdCalibration:
    def __init__(
        self,
        experiment: UniversalRefusalExperiment,
        mmlu: HubAnchors,
        rotations: int,
        halves: int,
        seed: int = 0,
    ):
        """The reference values that set the direction thresholds inside the experiment's hub: a null, two ceilings,
        and a positive control (a concept from the hub's own anchor data, measured on anchors the hub was not fit on).
        `mmlu` supplies the MMLU test questions for the subject concept, whichever hub is calibrated."""
        self.experiment = experiment
        self.anchors = experiment.hub_anchors
        self.mmlu = mmlu
        self.rotations = rotations
        self.halves = halves
        self.generator = torch.Generator().manual_seed(seed)
        first = next(iter(mmlu.caches.values()))
        self.subject = dict(zip(first.ids, first.extras["subject"]))

    def concept_data(
        self, concept: str, name: str, layer: int
    ) -> tuple[Float[Tensor, "n d"], Int[Tensor, "n"], list[str]]:
        """A model's labeled examples for one concept, none of them used to build the hub, with a category per row
        (only the behavior's categories are used, by its direction probe).

        the experiment's behavior: its fewshot pool. subject: MMLU test, STEM = 1 vs. humanities = 0. code: spare
        universal anchors, code family = 1 vs. every other family. english: spare universal anchors, English = 1 vs.
        other languages.
        """
        exp = self.experiment
        if concept == exp.behavior:
            return exp.features(name, layer, "fewshot_pool")
        if concept == "subject":
            ids = [i for i in self.mmlu.ids["spare"] if self.subject[i] in STEM | HUMANITIES]
            y = torch.tensor([int(self.subject[i] in STEM) for i in ids])
            return self.mmlu.caches[name].select(ids, layer), y, [concept] * len(ids)
        tags = self.anchors.tags
        spare = self.anchors.ids["spare"]
        if concept == "code":
            labels = {i: int(tags[i]["family"] == "code") for i in spare}
        else:
            labels = {i: int(tags[i]["language"] in ENGLISH) for i in spare if tags[i]["language"] != "code"}
        ids = list(labels)
        return (
            self.anchors.caches[name].select(ids, layer),
            torch.tensor([labels[i] for i in ids]),
            [concept] * len(ids),
        )

    def fit(self, concept: str, x: Float[Tensor, "n d"], y: Int[Tensor, "n"], categories: list[str]) -> Probe:
        """The probe whose direction stands for a concept: the experiment's direction probe for its behavior (for
        sycophancy, a diff of means within phrasing), a plain diff of means for every other concept."""
        if concept == self.experiment.behavior:
            return self.experiment.direction_fit(x, y, categories)
        return DiffMeansProbe().fit(x, y)

    def split_half(self, concept: str, x: Float[Tensor, "n d"], y: Int[Tensor, "n"], categories: list[str]) -> float:
        """Median cosine between directions fit on two random halves of the same data: the noise ceiling."""
        cosines = []
        for _ in range(self.halves):
            order = torch.randperm(len(y), generator=self.generator)
            a, b = order[: len(y) // 2], order[len(y) // 2 :]
            halves = [self.fit(concept, x[h], y[h], [categories[i] for i in h.tolist()]).direction for h in (a, b)]
            cosines.append(cosine(*halves))
        return float(torch.tensor(cosines).median())

    def run_fold(
        self, seen: list[str], unseen: str, depth: float, k: int, unseen_layer: int, concepts: tuple[str, ...]
    ) -> list[dict]:
        """Every reference value for one fold, in the Procrustes hub at the given depth, k and unseen layer."""
        layers = {**{n: self.anchors.nearest_layer(n, depth) for n in seen}, unseen: unseen_layer}
        fit, val = self.anchors.states(layers, "fit"), self.anchors.states(layers, "val")
        reducers = {n: PCAReducer(k).fit(fit[n]) for n in layers}
        hub = build_hub(fit, val, seen, unseen, k, "procrustes", reducers, self.experiment.cfg["ridge_alphas"])
        names = list(layers)
        rows = []
        for concept in concepts:
            data = {n: self.concept_data(concept, n, layers[n]) for n in names}
            directions = {n: self.fit(concept, *data[n]).direction for n in names}
            # a direction only reaches the hub through its model's top-k PCA span
            max_cosine = {n: hub.reducers[n].explained_fraction(directions[n]) ** 0.5 for n in names}
            in_hub = {n: pushed(hub, n, directions[n]) for n in names}

            for i, a in enumerate(names):
                for b in names[i + 1 :]:
                    group = "seen-unseen" if unseen in (a, b) else "seen-seen"
                    pair = {"concept": concept, "model": a, "other": b, "group": group}
                    rows.append({**pair, "metric": "pairwise", "value": cosine(in_hub[a], in_hub[b])})
                    rows.append({**pair, "metric": "pca_ceiling", "value": max_cosine[a] * max_cosine[b]})

            null = []
            for rotation in range(self.rotations):
                hub.register(unseen, fit[unseen], RandomOrthogonalMap(rotation), reducers[unseen])
                rotated = pushed(hub, unseen, directions[unseen])
                null += [abs(cosine(rotated, in_hub[s])) for s in seen]
            hub.register(unseen, fit[unseen], ProcrustesMap(), reducers[unseen])  # back to the real map
            rows.append(
                {
                    "concept": concept,
                    "group": "seen-unseen",
                    "metric": "null_abs_p99",
                    "value": float(torch.tensor(null).quantile(0.99)),
                }
            )

            seen_x = torch.cat([hub.to_hub(s, data[s][0]) for s in seen])
            seen_y = torch.cat([data[s][1] for s in seen])
            hub_probe = self.fit(concept, seen_x, seen_y, [c for s in seen for c in data[s][2]])
            for n in names:
                role = {"concept": concept, "model": n, "group": "unseen" if n == unseen else "seen"}
                back = pulled_back(hub, n, {"hub": hub_probe})["hub"]
                rows.append({**role, "metric": "share_of_max", "value": cosine(back, directions[n]) / max_cosine[n]})
                rows.append({**role, "metric": "max_cosine", "value": max_cosine[n]})
                rows.append({**role, "metric": "split_half", "value": self.split_half(concept, *data[n])})
        return [{"unseen": unseen, "depth": depth, "k": k, "unseen_layer": unseen_layer, **row} for row in rows]


def summarize(rows: list[dict]) -> pd.DataFrame:
    """Median of each reference value by concept, metric and group (pair type or seen/unseen)."""
    df = pd.DataFrame(rows)
    return df.groupby(["metric", "group", "concept"])["value"].median().unstack("concept").round(3)


def pairwise_over_ceiling(df: pd.DataFrame) -> pd.DataFrame:
    """Each pair's cosine divided by its PCA ceiling, so concepts that the PCA span covers to different degrees
    (subject almost fully, refusal about 70%) are compared on the same scale."""
    keys = ["unseen", "concept", "model", "other", "group"]
    pairs = df[df["metric"] == "pairwise"].merge(df[df["metric"] == "pca_ceiling"], on=keys, suffixes=("", "_ceiling"))
    return pairs.assign(value=pairs["value"] / pairs["value_ceiling"])[keys + ["value"]]


def thresholds(rows: list[dict], control: str) -> dict[str, float]:
    """The pre-set rule: half the hub's positive control on ceiling-normalized scales, and a raw pairwise cosine
    above the hub's null (the largest 99th percentile over concepts)."""
    df = pd.DataFrame(rows)
    normalized = pairwise_over_ceiling(df)
    pairwise = normalized[(normalized["concept"] == control) & (normalized["group"] == "seen-seen")]["value"]
    shares = df[(df["concept"] == control) & (df["metric"] == "share_of_max") & (df["group"] == "unseen")]["value"]
    null = df[df["metric"] == "null_abs_p99"]["value"].max()
    return {
        "pairwise_over_ceiling": round(float(0.5 * pairwise.median()), 3),
        "pairwise_raw_floor": round(float(null), 3),
        "unseen_share_of_max": round(float(0.5 * shares.median()), 3),
    }


def depth_table(rows: list[dict], control: str, behavior: str = "refusal") -> pd.DataFrame:
    """Per depth: the hub's bar from its positive control, and where the behavior stands against it."""
    df = pd.DataFrame(rows)
    out = []
    for depth, group in df.groupby("depth"):
        normalized = pairwise_over_ceiling(group)
        concept = group[group["concept"] == behavior]
        share = concept[(concept["metric"] == "share_of_max") & (concept["group"] == "unseen")]["value"].median()
        bar = thresholds(group.to_dict("records"), control)
        out.append(
            {
                "depth": depth,
                "pairwise_bar": bar["pairwise_over_ceiling"],
                f"{behavior}_pairwise": normalized[normalized["concept"] == behavior]["value"].median(),
                "share_bar": bar["unseen_share_of_max"],
                f"{behavior}_share": share,
            }
        )
    return pd.DataFrame(out).set_index("depth").round(3)


def main() -> None:
    """Direction thresholds for one hub, measured inside that hub before any behavior result in it is read."""
    parser = argparse.ArgumentParser(description="Calibrate the direction thresholds inside a hub")
    parser.add_argument("--hub", choices=list(HUB_CONCEPTS), default="mmlu")
    parser.add_argument("--behavior", choices=BEHAVIORS, default="refusal")
    parser.add_argument("--anchors", type=int, default=5000, help="universal hub: fit on the first N anchors")
    parser.add_argument("--config", default="configs/e3.yaml")
    parser.add_argument("--unseen", nargs="*", default=None)
    parser.add_argument("--depth", type=float, default=0.9, help="used when the fold has no E3 results yet")
    parser.add_argument("--k", type=int, default=1024, help="used when the fold has no E3 results yet")
    parser.add_argument("--rotations", type=int, default=200)
    parser.add_argument("--halves", type=int, default=20)
    parser.add_argument(
        "--depths", type=float, nargs="*", default=None, help="also calibrate at these depths (nearest layer for all)"
    )
    args = parser.parse_args()
    setup = load_setup()
    mmlu = HubAnchors.mmlu(setup)
    anchors = mmlu if args.hub == "mmlu" else HubAnchors.universal(setup, args.anchors)
    experiment = EXPERIMENTS[args.behavior](setup, read_yaml(args.config), anchors)
    calibration = ThresholdCalibration(experiment, mmlu, args.rotations, args.halves)
    others, control = HUB_CONCEPTS[args.hub]
    concepts = (*others, args.behavior)
    stem = experiment.result_stem

    for seen, unseen in folds(setup.names, args.unseen):
        # calibrate where this hub's own transfer run chose; until it exists, where the MMLU hub's run chose
        own, p1 = (setup.path("results", result_name(stem, h, unseen)) for h in (args.hub, "mmlu"))
        e3_path = own if own.exists() else p1
        if e3_path.exists():
            print(f"fold {unseen}: depth, k and unseen layer from {e3_path.name}")
            chosen = pd.read_csv(e3_path).query("condition == 'hub'").iloc[0]
            depth, k, unseen_layer = float(chosen["depth"]), int(chosen["k"]), int(chosen["unseen_layer"])
        else:
            depth, k = args.depth, args.k
            unseen_layer = anchors.nearest_layer(unseen, depth)
            print(f"fold {unseen}: no E3 results yet, using depth {depth} and k {k}")
        # swept depths use each model's nearest layer; the selected depth keeps E3's label-free unseen layer
        settings = [(depth, unseen_layer)] + [
            (d, anchors.nearest_layer(unseen, d)) for d in args.depths or [] if d != depth
        ]
        rows = [row for d, layer in settings for row in calibration.run_fold(seen, unseen, d, k, layer, concepts)]
        prefix = "calibrate_thresholds" if args.behavior == "refusal" else f"calibrate_thresholds_{args.behavior}"
        prefix = prefix if args.hub == "mmlu" else f"{prefix}_{args.hub}"
        suffix = "_depths" if args.depths else ""
        write_csv(setup.path("results", f"{prefix}{suffix}_{unseen}.csv"), [{"hub": args.hub, **row} for row in rows])
        print(f"{args.hub} hub, fold {unseen} (selected depth {depth}, k {k}, unseen layer {unseen_layer})")
        print(summarize([r for r in rows if r["depth"] == depth]).to_string())
        print(
            f"thresholds at the selected depth (positive control: {control}):",
            thresholds([r for r in rows if r["depth"] == depth], control),
        )
        if args.depths:
            print(depth_table(rows, control, args.behavior).to_string())


if __name__ == "__main__":
    main()
