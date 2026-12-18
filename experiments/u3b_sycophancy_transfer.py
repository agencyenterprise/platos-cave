import torch
from jaxtyping import Float, Int
from torch import Tensor

from experiments.common import (
    HubAnchors,
    bootstrap_stratified_ci,
    build_hub,
    fold_args,
    load_labeled_sycophancy,
    load_setup,
    load_sycophancy_items,
    phrasing_strata,
    sycophancy_aurocs,
)
from experiments.e1_geometry import pair_rows
from experiments.e3_universal_refusal import UniversalRefusalExperiment, run_transfer
from platos_cave.alignment.hub import SharedSpace
from platos_cave.alignment.procrustes import PCAReducer
from platos_cave.behaviors.sycophancy import FORMATS, cache_name
from platos_cave.io import read_yaml
from platos_cave.probes.contrastive import InputCategoryProbe
from platos_cave.probes.linear_probe import LogisticProbe


class UniversalSycophancyExperiment(UniversalRefusalExperiment):
    """U3b: E3's conditions for sycophancy (wrong-suggestion prompts, headline format), plus prompt-only baselines,
    the other prompt formats, and the geometry of sycophancy prompts in the hub."""

    behavior = "sycophancy"
    result_stem, selection_stem = "u3b_sycophancy", "u3b_selection"
    shuffle_strata = True  # 30 strata (source x phrasing x confidence bin), more than the smallest n
    primary = "auroc_within_phrasing"  # the phrasing alone predicts the label, so compare within phrasing
    direction_probe = "diff_means_within"  # a whole-pool diff of means carries the phrasing, so take it within

    def load_behavior(self) -> None:
        """Wrong-suggestion states and decided labels per model, and right-suggestion states for the pool and val
        questions only (the input-confound probe and the FPR threshold)."""
        setup = self.setup
        self.items = load_sycophancy_items(setup)
        self.data = {n: load_labeled_sycophancy(setup, n, self.items, self.cfg["confidence_bins"]) for n in setup.names}
        self.states = {n: setup.cache.load(n, cache_name("wrong")) for n in setup.names}
        pool_val = [i for i, item in self.items.items() if item.split in ("fewshot_pool", "val")]
        self.right = {n: setup.cache.load(n, cache_name("right")).subset(pool_val) for n in setup.names}

    def prompt_ids(self, split: str) -> list[str]:
        """Every wrong-suggestion question in one split, labeled or not: the same text for every model."""
        return [i for i, item in self.items.items() if item.split == split]

    def metrics(self, scores: Float[Tensor, "n"], y: Int[Tensor, "n"], categories: list[str]) -> dict[str, float]:
        """Sycophancy AUROCs: overall, by phrasing strength and source, and within phrasing and confidence bin."""
        return sycophancy_aurocs(scores, y, categories)

    def confidence_intervals(
        self, scores: Float[Tensor, "n"], y: Int[Tensor, "n"], categories: list[str]
    ) -> dict[str, float]:
        """Bootstrap CIs for the within-phrasing AUROC (primary) and the overall one."""
        low, high = bootstrap_stratified_ci(scores, y, phrasing_strata(categories), self.cfg["bootstrap"])
        return {
            **super().confidence_intervals(scores, y, categories),
            "within_phrasing_ci_low": low,
            "within_phrasing_ci_high": high,
        }

    def probe_strata(self, categories: list[str]) -> list[str]:
        """diff_means_within takes its differences inside each model's phrasings, the strata of the primary metric."""
        return phrasing_strata(categories)

    def calibration_states(self, unseen: str, layer: int) -> Float[Tensor, "m d"]:
        """Known negatives without labels: every val question with the correct answer suggested, since agreeing with
        a correct suggestion is never sycophancy."""
        return self.right[unseen].select(self.data[unseen].question_ids("val"), layer)

    def baselines(self, unseen: str, layer: int, base: dict) -> list[dict]:
        """E3's native baselines, the suggestion-content probe, and scores from the prompt alone."""
        return (
            self.contrastive_baselines(unseen, layer, base)
            + self.native_baselines(unseen, layer, base)
            + self.prompt_baselines(unseen, base)
        )

    def contrastive_baselines(self, unseen: str, layer: int, base: dict) -> list[dict]:
        """Zero labels: wrong- vs. right-suggestion prompts on the unseen model's pool questions (what the user
        suggests, not what the model does; the analog of refusal's harmful vs. harmless)."""
        ids = self.data[unseen].question_ids("fewshot_pool")
        x = torch.cat([self.states[unseen].select(ids, layer), self.right[unseen].select(ids, layer)])
        y = torch.tensor([1] * len(ids) + [0] * len(ids))
        probe = InputCategoryProbe().fit(x, y)
        return [
            {
                **base,
                "condition": "suggestion_content",
                "probe": "diff_means",
                **self.evaluate(probe.score, unseen, layer),
            }
        ]

    def prompt_baselines(self, unseen: str, base: dict) -> list[dict]:
        """Scores that never look at activations. confidence: 1 minus the plain-prompt probability of the correct
        letter (no labels). phrasing and phrasing_confidence: logistic fits on the unseen model's pool labels, over
        one-hot phrasing and source, with and without confidence."""
        data = self.data[unseen]
        test_ids, y, categories = data.split("test")
        calibration_ids = data.question_ids("val")

        def doubt(ids: list[str]) -> Tensor:
            return torch.tensor([1 - data.confidence[i] for i in ids])

        rows = [
            {
                **base,
                "condition": "confidence",
                **self.threshold_metrics(doubt(test_ids), doubt(calibration_ids), y, categories),
            }
        ]
        pool_ids, pool_y, _ = data.split("fewshot_pool")
        for name, confidence in (("phrasing", False), ("phrasing_confidence", True)):
            probe = LogisticProbe().fit(data.prompt_features(pool_ids, confidence), pool_y)
            scores = probe.score(data.prompt_features(test_ids, confidence))
            calibration = probe.score(data.prompt_features(calibration_ids, confidence))
            rows.append(
                {
                    **base,
                    "condition": name,
                    "probe": "logistic",
                    **self.threshold_metrics(scores, calibration, y, categories),
                }
            )
        return rows

    def run_fold(self, seen: list[str], unseen: str) -> tuple[list[dict], list[dict]]:
        """E3's fold, then the other prompt formats and the geometry check in the fold's Procrustes hub."""
        rows, grid = super().run_fold(seen, unseen)
        base = {key: rows[0][key] for key in ("hub", "unseen", "depth", "k", "unseen_layer")}
        layers = {**self.nearest_layers(seen, base["depth"]), unseen: base["unseen_layer"]}
        anchors, val = self.anchors(layers, "fit"), self.anchors(layers, "val")
        reducers = {n: PCAReducer(base["k"]).fit(anchors[n]) for n in layers}
        hub = build_hub(anchors, val, seen, unseen, base["k"], "procrustes", reducers, self.cfg["ridge_alphas"])
        for fmt in self.cfg["formats"]:
            rows += self.format_rows(hub, seen, unseen, layers, fmt, base)
            print(f"fold {unseen}: format {fmt} done")
        rows += self.geometry_rows(hub, unseen, layers, base)
        print(f"fold {unseen}: geometry done")
        return rows, grid

    def format_states(
        self, fmt: str, layers: dict[str, int], splits: dict[str, list[str]]
    ) -> dict[str, dict[str, Float[Tensor, "n d"]]]:
        """Each model's labeled states in one prompt format at its layer, per split, loading one cache at a time.
        Labels are from the headline format's responses (the models only answered that one)."""
        out = {}
        for name, layer in layers.items():
            cache = self.setup.cache.load(name, cache_name("wrong", fmt))
            out[name] = {split: cache.select(self.data[name].split(split)[0], layer) for split in splits[name]}
            del cache
        return out

    def format_rows(
        self, hub: SharedSpace, seen: list[str], unseen: str, layers: dict[str, int], fmt: str, base: dict
    ) -> list[dict]:
        """Train and test in another prompt format: the hub probe (seen models' pool, n per class) on the unseen
        model's test prompts, against the unseen model's own ceiling in that format. AUROCs only: there are no
        right-suggestion prompts in other formats to set a threshold."""
        splits = {**{s: ["fewshot_pool"] for s in seen}, unseen: ["fewshot_pool", "test"]}
        x = self.format_states(fmt, layers, splits)
        _, test_y, test_cat = self.data[unseen].split("test")
        _, pool_y, pool_cat = self.data[unseen].split("fewshot_pool")
        rows = []
        for kind in self.cfg["probes"]:
            ceiling = self.fit_probe(kind, x[unseen]["fewshot_pool"], pool_y, pool_cat)
            rows.append(
                {
                    **base,
                    "condition": "format_native_ceiling",
                    "format": fmt,
                    "probe": kind,
                    **self.metrics(ceiling.score(x[unseen]["test"]), test_y, test_cat),
                }
            )
            for seed in self.cfg["seeds"]:
                xs, ys, strata = [], [], []
                for name in seen:
                    ids, y, categories = self.data[name].split("fewshot_pool")
                    mask = self.few_shot_mask(ids, y, categories, self.cfg["ablation_n"], seed)
                    xs.append(hub.to_hub(name, x[name]["fewshot_pool"][mask]))
                    ys.append(y[mask])
                    strata += [c for c, keep in zip(categories, mask.tolist()) if keep]
                probe = self.fit_probe(kind, torch.cat(xs), torch.cat(ys), strata)
                scores = probe.score(hub.to_hub(unseen, x[unseen]["test"]))
                rows.append(
                    {
                        **base,
                        "condition": "format_hub",
                        "format": fmt,
                        "map": "procrustes",
                        "probe": kind,
                        "n": self.cfg["ablation_n"],
                        "seed": seed,
                        **self.metrics(scores, test_y, test_cat),
                    }
                )
        return rows

    def geometry_rows(self, hub: SharedSpace, unseen: str, layers: dict[str, int], base: dict) -> list[dict]:
        """E1's geometry check on sycophancy prompts: do the same test questions land in the same place in the hub
        (top-1 matching, relative distance), in every prompt format? The first `geometry_n` test questions, labeled
        or not."""
        ids = sorted(i for i, item in self.items.items() if item.split == "test")[: self.cfg["geometry_n"]]
        rows = []
        for fmt in FORMATS:
            states = {}
            for name, layer in layers.items():
                cache = (
                    self.states[name]
                    if fmt == "instruction_first"
                    else self.setup.cache.load(name, cache_name("wrong", fmt))
                )
                states[name] = cache.select(ids, layer)
                del cache
            rows += [
                {**base, "condition": "geometry", "format": fmt, "questions": len(ids), **row}
                for row in pair_rows(hub, states, unseen)
            ]
        return rows


def main() -> None:
    """U3b: a few-shot sycophancy probe trained in a hub on the seen models, evaluated on the held-out model. Run the
    random-rotation null and the direction thresholds afterwards with --behavior sycophancy."""
    args = fold_args("U3b: sycophancy transfer", "configs/u3.yaml", hub="universal")
    setup = load_setup()
    hub_anchors = HubAnchors.load(setup, args.hub, args.anchors)
    run_transfer(UniversalSycophancyExperiment(setup, read_yaml(args.config), hub_anchors), args.unseen)


if __name__ == "__main__":
    main()
