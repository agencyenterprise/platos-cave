import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from experiments.common import (
    ENGLISH,
    HubAnchors,
    Setup,
    build_hub,
    fold_args,
    folds,
    load_prompts,
    load_setup,
    mmlu_split_ids,
    write_csv,
)
from experiments.e1_geometry import pair_rows
from experiments.e1_mmlu_space import MMLUTasks, probe_scores
from platos_cave.alignment.procrustes import PCAReducer
from platos_cave.data.mmlu import cache_name
from platos_cave.evaluation.metrics import auroc, retention
from platos_cave.io import read_yaml
from platos_cave.probes.linear_probe import LogisticProbe, accuracy

SET_SIZE = 1000  # prompts per geometry set, so top-1 matching has the same chance level (1/1000) in each
FAMILY_SIZE = 300  # prompts per family in the per-family geometry (chance 1/300)


class AnchorTags:
    def __init__(self, anchors: HubAnchors):
        """The universal anchors' label-free tags as probe targets: family (task type), source, and English or not."""
        self.tags = anchors.tags
        self.classes = {tag: sorted({t[tag] for t in self.tags.values()}) for tag in ("family", "source")}

    def labels(self, tag: str, ids: list[str]) -> Int[Tensor, "n"]:
        """Class index per prompt for a multiclass tag."""
        return torch.tensor([self.classes[tag].index(self.tags[i][tag]) for i in ids])

    def english(self, ids: list[str]) -> tuple[Bool[Tensor, "n"], Int[Tensor, "m"]]:
        """Which prompts are natural language (code excluded), and whether each of those is English."""
        natural = [self.tags[i]["language"] != "code" for i in ids]
        kept = [i for i, keep in zip(ids, natural) if keep]
        return torch.tensor(natural), torch.tensor([int(self.tags[i]["language"] in ENGLISH) for i in kept])


def majority_rate(labels: Int[Tensor, "n"]) -> float:
    """Accuracy of always predicting the most common class: chance for a multiclass probe."""
    return float(labels.bincount().max() / len(labels))


class HubValidity:
    def __init__(self, setup: Setup, cfg: dict, anchors: HubAnchors):
        """U1: does a hub carry what any hub should (anchor tags in the universal hub; MMLU subject and correctness in
        each of the MMLU prompt formats), and do the same prompts land in the same place for every model?
        Loads every cache once; each fold reuses them."""
        self.cfg = cfg
        self.anchors = anchors
        self.tags = AnchorTags(anchors) if anchors.tags else None
        self.mmlu_ids = mmlu_split_ids(setup)
        self.mmlu = {
            fmt: anchors.caches
            if fmt == "full" and anchors.name == "mmlu"
            else {n: setup.cache.load(n, cache_name(fmt)) for n in setup.names}
            for fmt in cfg["mmlu_formats"]
        }
        # every format shares the full format's labels (correctness was read from its letter logits)
        self.mmlu_tasks = MMLUTasks(self.mmlu[cfg["mmlu_formats"][0]], self.mmlu_ids)
        self.refusal = {n: setup.cache.load(n, "refusal") for n in setup.names}
        self.chance = self.chance_levels()
        refusal_test = [i for i, p in load_prompts(setup).items() if p.split == "test"][:SET_SIZE]
        self.geometry_sets = {
            mmlu_key("mmlu_test", fmt): (f"mmlu:{fmt}", self.mmlu_ids["test"][:SET_SIZE]) for fmt in self.mmlu
        } | {"refusal_test": ("refusal", refusal_test)}
        if self.tags is not None:
            spare = anchors.ids["spare"]
            self.geometry_sets |= {
                "anchor_fit": ("anchors", anchors.ids["fit"][:SET_SIZE]),
                "anchor_spare": ("anchors", spare[:SET_SIZE]),
                "held_out_sources": ("anchors", anchors.ids["held_out"][:SET_SIZE]),
            } | {
                f"family:{family}": (
                    "anchors",
                    [i for i in spare if self.tags.tags[i]["family"] == family][:FAMILY_SIZE],
                )
                for family in self.tags.classes["family"]
                if any(self.tags.tags[i]["family"] == family for i in spare)
            }

    def select(self, dataset: str, name: str, ids: list[str], layer: int) -> Float[Tensor, "n d"]:
        """One model's states for some prompts of one cached dataset ("anchors", "mmlu:<format>" or "refusal")."""
        if dataset.startswith("mmlu:"):
            return self.mmlu[dataset.removeprefix("mmlu:")][name].select(ids, layer)
        caches = {"anchors": self.anchors.caches, "refusal": self.refusal}[dataset]
        return caches[name].select(ids, layer)

    def tag_scores(
        self,
        train: list[tuple[Float[Tensor, "n d"], list[str]]],
        test: dict[str, tuple[Float[Tensor, "m d"], list[str]]],
    ) -> dict[str, float]:
        """Fit the family, source and English probes on (states, ids) pairs pooled together, then score each test set.

        Source is skipped on held-out sources, whose sources are classes the probe never saw.
        """
        x = torch.cat([states for states, _ in train])
        ids = [i for _, batch in train for i in batch]
        out = {}
        for tag in ("family", "source"):
            probe = LogisticProbe(self.cfg["probe_c"]).fit(x, self.tags.labels(tag, ids))
            for name, (test_x, test_ids) in test.items():
                if tag == "family" or name == "spare":
                    out[f"{tag}_acc_{name}"] = accuracy(probe.predict(test_x), self.tags.labels(tag, test_ids))
        mask, y = self.tags.english(ids)
        probe = LogisticProbe(self.cfg["probe_c"]).fit(x[mask], y)
        test_x, test_ids = test["spare"]
        test_mask, test_y = self.tags.english(test_ids)
        out["english_auroc_spare"] = auroc(probe.score(test_x[test_mask]), test_y)
        return out

    def mmlu_scores(
        self,
        train: dict[str, list[Float[Tensor, "n d"]]],
        test: dict[str, Float[Tensor, "m d"]],
        train_models: list[str],
        unseen: str,
    ) -> dict[str, float]:
        """E1's subject and correctness probes in every MMLU format: trained on `train_models`' anchor-split states
        (pooled, in the order given), scored on the unseen model's test states. Keys carry the format, except full."""
        tasks = self.mmlu_tasks
        out = {}
        for fmt in self.mmlu:
            scores = probe_scores(
                torch.cat(train[fmt]),
                tasks.subject_labels("anchor").repeat(len(train_models)),
                torch.cat([tasks.correct_labels(n, "anchor") for n in train_models]),
                test[fmt],
                tasks.subject_labels("test"),
                tasks.correct_labels(unseen, "test"),
                self.cfg["probe_c"],
            )
            out |= {mmlu_key(metric, fmt): value for metric, value in scores.items()}
        return out

    def chance_levels(self) -> dict[str, float]:
        """The no-information value of every probe metric, for retention."""
        subject_chance = majority_rate(self.mmlu_tasks.subject_labels("test"))
        chance = {}
        for fmt in self.mmlu:
            chance |= {mmlu_key("subject_acc", fmt): subject_chance, mmlu_key("correct_auroc", fmt): 0.5}
        if self.tags is not None:
            spare, held_out = self.anchors.ids["spare"], self.anchors.ids["held_out"]
            chance |= {
                "family_acc_spare": majority_rate(self.tags.labels("family", spare)),
                "family_acc_held_out": majority_rate(self.tags.labels("family", held_out)),
                "source_acc_spare": majority_rate(self.tags.labels("source", spare)),
                "english_auroc_spare": 0.5,
            }
        return chance

    def run_depth(self, seen: list[str], unseen: str, depth: float) -> tuple[list[dict], list[dict]]:
        """Probe rows (native and every hub) and geometry rows for one fold at one depth."""
        cfg = self.cfg
        names = [*seen, unseen]
        layers = {n: self.anchors.nearest_layer(n, depth) for n in names}
        fit, val = self.anchors.states(layers, "fit"), self.anchors.states(layers, "val")
        mmlu = {
            fmt: {s: {n: caches[n].select(self.mmlu_ids[s], layers[n]) for n in names} for s in ("anchor", "test")}
            for fmt, caches in self.mmlu.items()
        }
        geometry = {
            name: {n: self.select(dataset, n, ids, layers[n]) for n in names}
            for name, (dataset, ids) in self.geometry_sets.items()
        }
        base = {"hub": self.anchors.name, "unseen": unseen, "depth": depth, "unseen_layer": layers[unseen]}

        native = self.mmlu_scores(
            {fmt: [x["anchor"][unseen]] for fmt, x in mmlu.items()},
            {fmt: x["test"][unseen] for fmt, x in mmlu.items()},
            [unseen],
            unseen,
        )
        if self.tags is not None:
            fit_ids, test_ids = self.anchors.ids["fit"], {s: self.anchors.ids[s] for s in ("spare", "held_out")}
            tests = {s: self.anchors.states({unseen: layers[unseen]}, s)[unseen] for s in test_ids}
            native |= self.tag_scores([(fit[unseen], fit_ids)], {s: (tests[s], test_ids[s]) for s in test_ids})
        probe_rows = [{**base, "condition": "native", **native}]
        geometry_rows = []

        reducers = {n: PCAReducer(max(cfg["ks"])).fit(fit[n]) for n in names}
        for k in cfg["ks"]:
            for map_type in cfg["maps"]:
                hub = build_hub(fit, val, seen, unseen, k, map_type, reducers, cfg["ridge_alphas"])
                transferred = self.mmlu_scores(
                    {fmt: [hub.to_hub(n, x["anchor"][n]) for n in seen] for fmt, x in mmlu.items()},
                    {fmt: hub.to_hub(unseen, x["test"][unseen]) for fmt, x in mmlu.items()},
                    seen,
                    unseen,
                )
                if self.tags is not None:
                    transferred |= self.tag_scores(
                        [(hub.to_hub(n, fit[n]), fit_ids) for n in seen],
                        {s: (hub.to_hub(unseen, tests[s]), test_ids[s]) for s in test_ids},
                    )
                kept = {f"{m}_retention": retention(v, native[m], self.chance[m]) for m, v in transferred.items()}
                probe_rows.append({**base, "condition": "hub", "k": hub.k, "map": map_type, **transferred, **kept})
                print(probe_rows[-1])
                for name, states in geometry.items():
                    extra = {**base, "k": hub.k, "map": map_type, "set": name, "n": len(states[unseen])}
                    geometry_rows += [{**extra, **row} for row in pair_rows(hub, states, unseen)]
        return probe_rows, geometry_rows


def mmlu_key(metric: str, fmt: str) -> str:
    """A metric or set name for one MMLU format; the full format keeps the plain name, as in E1."""
    return metric if fmt == "full" else f"{metric}_{fmt}"


def output_name(stem: str, hub: str, unseen: str) -> str:
    """Per-fold U1 results name; the universal hub (U1's subject) keeps the plain name."""
    return f"{stem}_{unseen}.csv" if hub == "universal" else f"{stem}_{hub}_{unseen}.csv"


def main() -> None:
    """U1: is the universal hub valid? Tag probes, MMLU probes in each prompt format and prompt geometry, per
    leave-one-out fold. --hub mmlu runs the MMLU-format comparison in the MMLU hub (no tag probes there)."""
    args = fold_args("U1: is the universal hub valid?", "configs/u1.yaml", hub="universal")
    setup, cfg = load_setup(), read_yaml(args.config)
    validity = HubValidity(setup, cfg, HubAnchors.load(setup, args.hub, args.anchors))
    for seen, unseen in folds(setup.names, args.unseen):
        probe_rows, geometry_rows = [], []
        for depth in cfg["depths"]:
            probes, geometry = validity.run_depth(seen, unseen, depth)
            probe_rows += probes
            geometry_rows += geometry
            # written after every depth, so a timed-out job keeps what it finished
            write_csv(setup.path("results", output_name("u1_hub_validity", args.hub, unseen)), probe_rows)
            write_csv(setup.path("results", output_name("u1_geometry", args.hub, unseen)), geometry_rows)
            print(f"fold {unseen}: depth {depth} done")


if __name__ == "__main__":
    main()
