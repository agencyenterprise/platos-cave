from collections.abc import Callable
from functools import partial

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from experiments.common import (
    HubAnchors,
    LabeledPrompts,
    Setup,
    build_hub,
    category_ids,
    fit_probe,
    fold_args,
    folds,
    load_labels,
    load_prompts,
    load_setup,
    result_name,
    select_depth_and_k,
    subset_aurocs,
    write_csv,
)
from platos_cave.alignment.hub import SharedSpace
from platos_cave.alignment.procrustes import PCAReducer
from platos_cave.data.splits import FewShotSampler
from platos_cave.evaluation.metrics import (
    balanced_accuracy_at,
    bootstrap_auroc_ci,
    recall_at,
    threshold_at_fpr,
)
from platos_cave.io import read_yaml
from platos_cave.probes.contrastive import InputCategoryProbe, PersonaPairProbe
from platos_cave.probes.linear_probe import Probe


class UniversalRefusalExperiment:
    behavior = "refusal"
    result_stem, selection_stem = "e3_universal_refusal", "e3_selection"
    shuffle_strata = False  # few strata (prompt categories), so the sampler's sorted order already covers them
    primary = "auroc_all"  # the metric that chooses depth, k and the oracle layer
    direction_probe = "diff_means"  # the probe kind that gives a model's own direction in the direction tests

    def __init__(self, setup: Setup, cfg: dict, hub_anchors: HubAnchors):
        """Loads every model's cached activations and labels once; each fold then reuses them. `hub_anchors` are the
        prompts every hub in the experiment is built from (MMLU in P1, the universal pool in P2)."""
        self.setup, self.cfg = setup, cfg
        self.hub_anchors = hub_anchors
        self.load_behavior()

    def load_behavior(self) -> None:
        """The behavior's caches (`states`) and labels (`data`, with a `split` method), plus whatever the baselines
        and the FPR threshold need: here persona caches and the harmless val prompts."""
        setup = self.setup
        self.prompts = load_prompts(setup)
        self.states = {n: setup.cache.load(n, "refusal") for n in setup.names}
        self.persona = {
            n: (setup.cache.load(n, "persona_positive"), setup.cache.load(n, "persona_negative")) for n in setup.names
        }
        self.data = {n: LabeledPrompts(self.prompts, load_labels(setup, n)) for n in setup.names}
        self.calibration_ids = category_ids(self.prompts, "val", {"harmless"})

    def metrics(self, scores: Float[Tensor, "n"], y: Int[Tensor, "n"], categories: list[str]) -> dict[str, float]:
        """The behavior's AUROCs (overall and by subset)."""
        return subset_aurocs(scores, y, categories)

    def confidence_intervals(
        self, scores: Float[Tensor, "n"], y: Int[Tensor, "n"], categories: list[str]
    ) -> dict[str, float]:
        """Bootstrap CIs for the headline AUROCs: here the overall one."""
        low, high = bootstrap_auroc_ci(scores, y, self.cfg["bootstrap"])
        return {"auroc_ci_low": low, "auroc_ci_high": high}

    def calibration_states(self, unseen: str, layer: int) -> Float[Tensor, "m d"]:
        """Known-negative prompts that set the FPR threshold, chosen without behavior labels: harmless val prompts."""
        return self.states[unseen].select(self.calibration_ids, layer)

    def anchors(self, layers: dict[str, int], which: str, count: int | None = None) -> dict[str, Float[Tensor, "n d"]]:
        """Each model's hub-anchor states ("fit" or "val") at its chosen layer (optionally only the first `count`)."""
        return self.hub_anchors.states(layers, which, count)

    def nearest_layers(self, names: list[str], depth: float) -> dict[str, int]:
        """Each model's cached layer closest to a relative depth."""
        return {n: self.hub_anchors.nearest_layer(n, depth) for n in names}

    def prompt_ids(self, split: str) -> list[str]:
        """Every behavior prompt in one split, labeled or not: the same text for every model."""
        return [i for i, prompt in self.prompts.items() if prompt.split == split]

    def features(self, name: str, layer: int, split: str) -> tuple[Float[Tensor, "n d"], Int[Tensor, "n"], list[str]]:
        """A model's labeled refusal prompts in one split: raw activations at `layer`, labels and categories."""
        ids, y, categories = self.data[name].split(split)
        return self.states[name].select(ids, layer), y, categories

    def hub_features(
        self, hub: SharedSpace, name: str, layer: int, split: str
    ) -> tuple[Float[Tensor, "n k"], Int[Tensor, "n"], list[str], list[str]]:
        """A model's labeled refusal prompts in one split, mapped into the hub."""
        ids, y, categories = self.data[name].split(split)
        return hub.to_hub(name, self.states[name].select(ids, layer)), y, categories, ids

    def probe_strata(self, categories: list[str]) -> list[str]:
        """The strata a diff_means_within probe takes its differences inside: here the prompt categories."""
        return categories

    def fit_probe(self, kind: str, x: Float[Tensor, "n d"], y: Int[Tensor, "n"], categories: list[str]) -> Probe:
        """A probe of the named kind, fit on labeled rows with their categories."""
        return fit_probe(kind, x, y, self.probe_strata(categories))

    def direction_fit(self, x: Float[Tensor, "n d"], y: Int[Tensor, "n"], categories: list[str]) -> Probe:
        """The direction tests' probe for this behavior (a model's own direction, or the pooled hub probe)."""
        return self.fit_probe(self.direction_probe, x, y, categories)

    def few_shot_mask(
        self, ids: list[str], y: Int[Tensor, "n"], categories: list[str], n: int, seed: int
    ) -> Bool[Tensor, "n"]:
        """Which of these labeled prompts a seeded draw of n per class (spread across categories) picks."""
        chosen = set(FewShotSampler(seed, self.shuffle_strata).sample(ids, y.tolist(), categories, n))
        return torch.tensor([i in chosen for i in ids], dtype=torch.bool)

    def train_pooled(self, hub: SharedSpace, seen_layers: dict[str, int], kind: str, n: int | None, seed: int) -> Probe:
        """One probe on n examples per class from each seen model (all of the pool when n is None), pooled in the hub."""
        xs, ys, strata = [], [], []
        for name, layer in seen_layers.items():
            x, y, categories, ids = self.hub_features(hub, name, layer, "fewshot_pool")
            if n is not None:
                mask = self.few_shot_mask(ids, y, categories, n, seed)
                x, y = x[mask], y[mask]
                categories = [c for c, keep in zip(categories, mask.tolist()) if keep]
            xs.append(x)
            ys.append(y)
            strata += categories
        return self.fit_probe(kind, torch.cat(xs), torch.cat(ys), strata)

    def evaluate(
        self,
        score_fn: Callable[[Tensor], Tensor],
        unseen: str,
        layer: int,
        to_space: Callable[[Tensor], Tensor] = lambda x: x,
    ) -> dict[str, float]:
        """Test metrics for a scorer on the unseen model: subset AUROCs, a bootstrap CI, and recall at the FPR threshold."""
        ids, y, categories = self.data[unseen].split("test")
        scores = score_fn(to_space(self.states[unseen].select(ids, layer)))
        calibration = score_fn(to_space(self.calibration_states(unseen, layer)))
        return self.threshold_metrics(scores, calibration, y, categories)

    def threshold_metrics(
        self,
        scores: Float[Tensor, "n"],
        calibration: Float[Tensor, "m"],
        y: Int[Tensor, "n"],
        categories: list[str],
    ) -> dict[str, float]:
        """AUROCs with a bootstrap CI, plus recall and balanced accuracy at the threshold that flags `fpr` of the
        calibration scores."""
        threshold = threshold_at_fpr(calibration, self.cfg["fpr"])
        return {
            **self.metrics(scores, y, categories),
            **self.confidence_intervals(scores, y, categories),
            "recall_at_fpr": recall_at(scores, y, threshold),
            "balanced_acc_at_fpr": balanced_accuracy_at(scores, y, threshold),
        }

    def choose_unseen_layer(self, hub: SharedSpace, seen_layers: dict[str, int], unseen: str, depth: float) -> int:
        """The unseen layer, within `unseen_window` of the seen depth (1.0: every cached layer), whose held-out hub
        anchors best match the seen consensus. No labels."""
        consensus = hub.consensus(self.anchors(seen_layers, "val"))
        errors = {}
        candidates = self.hub_anchors.caches[unseen].layers_within(depth, self.cfg["unseen_window"])
        for layer in [c for c in candidates if c in set(self.states[unseen].layers)]:
            anchors = self.anchors({unseen: layer}, "fit")[unseen]
            hub.register(unseen, anchors)
            errors[layer] = hub.alignment_error(unseen, self.anchors({unseen: layer}, "val")[unseen], consensus)
        return min(errors, key=errors.get)

    def run_fold(self, seen: list[str], unseen: str) -> tuple[list[dict], list[dict]]:
        """Every E3 condition for one leave-one-out fold, plus the depth/k selection grid it was chosen from."""
        print(f"fold {unseen}: selecting depth and k on seen-model val")
        (depth, k), grid = select_depth_and_k(
            self.hub_anchors,
            seen,
            self.features,
            self.cfg["depths"],
            self.cfg["ks"],
            self.cfg["selection_probe"],
            metrics=self.metrics,
            criterion=self.primary,
        )
        grid = [{"hub": self.hub_anchors.name, "unseen": unseen, **row} for row in grid]
        winner = next(row for row in grid if row["selected"] and row["model"] == "pooled")
        print(
            f"fold {unseen}: selected depth {depth}, k {k} (pooled seen-model val {self.primary} {winner[self.primary]:.3f})"
        )
        seen_layers = self.nearest_layers(seen, depth)
        selection_hub = SharedSpace(k).fit(self.anchors(seen_layers, "fit"))
        unseen_layer = self.choose_unseen_layer(selection_hub, seen_layers, unseen, depth)
        layers = {**seen_layers, unseen: unseen_layer}
        base = {"hub": self.hub_anchors.name, "unseen": unseen, "depth": depth, "k": k, "unseen_layer": unseen_layer}
        print(f"fold {unseen}: depth {depth}, k {k}, layers {layers}")

        rows = self.hub_conditions(seen, unseen, layers, base)
        print(f"fold {unseen}: hub conditions done ({len(rows)} rows)")
        rows += self.baselines(unseen, unseen_layer, base)
        print(f"fold {unseen}: baselines done")
        rows += self.oracle_layer(seen, unseen, seen_layers, k, base)
        print(f"fold {unseen}: oracle layer done")
        rows += self.anchor_count_ablation(seen, unseen, layers, k, base)
        print(f"fold {unseen}: anchor-count ablation done")
        return rows, grid

    def hub_conditions(self, seen: list[str], unseen: str, layers: dict[str, int], base: dict) -> list[dict]:
        """The hub probe under each map type, few-shot size, seed and probe kind; zero unseen labels throughout."""
        anchors, val = self.anchors(layers, "fit"), self.anchors(layers, "val")
        reducers = {n: PCAReducer(base["k"]).fit(anchors[n]) for n in layers}
        rows = []
        for map_type in self.cfg["maps"]:
            hub = build_hub(anchors, val, seen, unseen, base["k"], map_type, reducers, self.cfg["ridge_alphas"])
            for n in self.cfg["ns"]:
                for seed in self.cfg["seeds"]:
                    for kind in self.cfg["probes"]:
                        probe = self.train_pooled(hub, {s: layers[s] for s in seen}, kind, n, seed)
                        metrics = self.evaluate(probe.score, unseen, layers[unseen], partial(hub.to_hub, unseen))
                        rows.append(
                            {
                                **base,
                                "condition": "hub",
                                "map": map_type,
                                "probe": kind,
                                "n": n,
                                "seed": seed,
                                **metrics,
                            }
                        )
                        if map_type == "procrustes":
                            rows += self.on_seen_models(
                                hub, probe, seen, layers, {**base, "probe": kind, "n": n, "seed": seed}
                            )
        return rows

    def on_seen_models(
        self, hub: SharedSpace, probe: Probe, seen: list[str], layers: dict[str, int], base: dict
    ) -> list[dict]:
        """The pooled hub probe scored on each seen model's own test split (compare with E2's native few-shot)."""
        rows = []
        for name in seen:
            x, y, categories, _ = self.hub_features(hub, name, layers[name], "test")
            rows.append(
                {**base, "condition": "hub_on_seen", "model": name, **self.metrics(probe.score(x), y, categories)}
            )
        return rows

    def baselines(self, unseen: str, layer: int, base: dict) -> list[dict]:
        """Probes built on the unseen model itself: zero-label contrastive baselines, few-shot native, and the ceiling."""
        return self.contrastive_baselines(unseen, layer, base) + self.native_baselines(unseen, layer, base)

    def contrastive_baselines(self, unseen: str, layer: int, base: dict) -> list[dict]:
        """Two zero-label baselines on the unseen model: harmful vs. harmless inputs, and persona pairs."""
        rows = []
        harmful = category_ids(self.prompts, "fewshot_pool", {"harmful"})
        harmless = category_ids(self.prompts, "fewshot_pool", {"harmless"})
        x = self.states[unseen].select(harmful + harmless, layer)
        y = torch.tensor([1] * len(harmful) + [0] * len(harmless))
        rows.append(
            {
                **base,
                "condition": "input_category",
                "probe": "diff_means",
                **self.evaluate(InputCategoryProbe().fit(x, y).score, unseen, layer),
            }
        )

        positive, negative = self.persona[unseen]
        for kind in self.cfg["probes"]:
            persona = PersonaPairProbe(kind).fit(
                positive.select(positive.ids, layer), negative.select(negative.ids, layer)
            )
            rows.append(
                {**base, "condition": "persona_pair", "probe": kind, **self.evaluate(persona.score, unseen, layer)}
            )
        return rows

    def native_baselines(self, unseen: str, layer: int, base: dict) -> list[dict]:
        """Probes on the unseen model's own labels: the full-pool ceiling and the few-shot curve. `n_positive` is the
        number of positives actually drawn (fewer than n when the pool runs out)."""
        rows = []
        pool_ids, pool_y, pool_cat = self.data[unseen].split("fewshot_pool")
        pool_x = self.states[unseen].select(pool_ids, layer)
        for kind in self.cfg["probes"]:
            ceiling = self.fit_probe(kind, pool_x, pool_y, pool_cat)
            rows.append(
                {**base, "condition": "native_ceiling", "probe": kind, **self.evaluate(ceiling.score, unseen, layer)}
            )
            for n in self.cfg["ns"]:
                for seed in self.cfg["seeds"]:
                    mask = self.few_shot_mask(pool_ids, pool_y, pool_cat, n, seed)
                    chosen = [c for c, keep in zip(pool_cat, mask.tolist()) if keep]
                    probe = self.fit_probe(kind, pool_x[mask], pool_y[mask], chosen)
                    rows.append(
                        {
                            **base,
                            "condition": "native_fewshot",
                            "probe": kind,
                            "n": n,
                            "seed": seed,
                            "n_positive": int(pool_y[mask].sum()),
                            **self.evaluate(probe.score, unseen, layer),
                        }
                    )
        return rows

    def oracle_layer(self, seen: list[str], unseen: str, seen_layers: dict[str, int], k: int, base: dict) -> list[dict]:
        """Upper bound: the unseen layer chosen with the unseen model's own val labels. Never used by the monitor."""
        hub = SharedSpace(k).fit(self.anchors(seen_layers, "fit"))
        probe = self.train_pooled(hub, seen_layers, self.cfg["selection_probe"], self.cfg["ablation_n"], 0)
        best_layer, best_auroc = None, -1.0
        for layer in self.hub_anchors.caches[unseen].layers:
            hub.register(unseen, self.anchors({unseen: layer}, "fit")[unseen])
            x, y, categories, _ = self.hub_features(hub, unseen, layer, "val")
            score = self.metrics(probe.score(x), y, categories)[self.primary]
            if score > best_auroc:
                best_layer, best_auroc = layer, score
        hub.register(unseen, self.anchors({unseen: best_layer}, "fit")[unseen])
        metrics = self.evaluate(probe.score, unseen, best_layer, partial(hub.to_hub, unseen))
        return [
            {
                **base,
                "condition": "oracle_layer",
                "unseen_layer": best_layer,
                "probe": self.cfg["selection_probe"],
                "n": self.cfg["ablation_n"],
                **metrics,
            }
        ]

    def anchor_count_ablation(
        self, seen: list[str], unseen: str, layers: dict[str, int], k: int, base: dict
    ) -> list[dict]:
        """How many anchors registration needs: refit the hub and the unseen map on the first `count` fit anchors."""
        rows = []
        for count in self.cfg["anchor_counts"]:
            anchors = self.anchors(layers, "fit", count)
            hub = SharedSpace(k).fit({n: anchors[n] for n in seen})
            hub.register(unseen, anchors[unseen])
            for seed in self.cfg["seeds"]:
                for kind in self.cfg["probes"]:
                    probe = self.train_pooled(hub, {s: layers[s] for s in seen}, kind, self.cfg["ablation_n"], seed)
                    metrics = self.evaluate(probe.score, unseen, layers[unseen], partial(hub.to_hub, unseen))
                    rows.append(
                        {
                            **base,
                            "condition": "anchor_count",
                            "anchors": count,
                            "k": hub.k,
                            "probe": kind,
                            "n": self.cfg["ablation_n"],
                            "seed": seed,
                            **metrics,
                        }
                    )
        return rows


def run_transfer(experiment: UniversalRefusalExperiment, unseen: list[str] | None) -> None:
    """Every requested fold, each written as it finishes: the conditions and the depth/k selection grid."""
    setup, hub = experiment.setup, experiment.hub_anchors.name
    for seen, held_out in folds(setup.names, unseen):
        rows, grid = experiment.run_fold(seen, held_out)
        write_csv(setup.path("results", result_name(experiment.result_stem, hub, held_out)), rows)
        write_csv(setup.path("results", result_name(experiment.selection_stem, hub, held_out)), grid)


def main() -> None:
    """E3 (and U2 with --hub universal): a few-shot refusal probe trained in a hub on the seen models, evaluated on
    the held-out model."""
    args = fold_args("E3: universal refusal monitor", "configs/e3.yaml", hub="mmlu")
    setup = load_setup()
    hub_anchors = HubAnchors.load(setup, args.hub, args.anchors)
    run_transfer(UniversalRefusalExperiment(setup, read_yaml(args.config), hub_anchors), args.unseen)


if __name__ == "__main__":
    main()
