import argparse

import pandas as pd

from experiments.common import HubAnchors, folds, load_setup, write_csv
from experiments.e3_universal_refusal import UniversalRefusalExperiment
from experiments.transfer_experiments import BEHAVIORS, EXPERIMENTS
from experiments.u4_sweeps import headline
from platos_cave.alignment.hub import SharedSpace
from platos_cave.io import read_yaml

CONFIGS = {"refusal": "configs/e3.yaml", "sycophancy": "configs/u3.yaml"}
PRESET_WINDOW = 0.05  # the pre-set unseen-layer rule (d* ± 0.05), kept for comparison with the configs' window


class UnseenLayerCurve:
    def __init__(self, experiment: UniversalRefusalExperiment):
        """Which unseen layer to read, without labels: the hub (seen models at the headline depth and k) stays fixed,
        and every layer of the unseen model is registered in turn."""
        self.experiment = experiment

    def run_fold(self, seen: list[str], unseen: str, depth: float, k: int, headline_layer: int) -> list[dict]:
        """Per unseen layer: two label-free alignment errors against the seen models' consensus (on held-out anchors,
        and on the behavior's unlabeled val prompts), the hub probes' transfer on val and test, and the unseen
        model's own ceiling at that layer for reference."""
        exp = self.experiment
        cfg = exp.cfg
        seen_layers = exp.nearest_layers(seen, depth)
        hub = SharedSpace(k).fit(exp.anchors(seen_layers, "fit"))
        anchor_consensus = hub.consensus(exp.anchors(seen_layers, "val"))
        # the same prompt text in every model, labels never read
        cached = set.intersection(*(set(exp.states[n].ids) for n in [*seen, unseen]))
        prompt_ids = [i for i in exp.prompt_ids("val") if i in cached]
        prompt_consensus = hub.consensus({s: exp.states[s].select(prompt_ids, seen_layers[s]) for s in seen})
        probes = {
            (kind, seed): exp.train_pooled(hub, seen_layers, kind, cfg["ablation_n"], seed)
            for kind in cfg["probes"]
            for seed in cfg["seeds"]
        }

        anchor_cache, states = exp.hub_anchors.caches[unseen], exp.states[unseen]
        window = set(anchor_cache.layers_within(depth, PRESET_WINDOW))
        rows = []
        for layer in sorted(set(anchor_cache.layers) & set(states.layers)):
            hub.register(unseen, exp.anchors({unseen: layer}, "fit")[unseen])
            base = {
                "hub": exp.hub_anchors.name,
                "unseen": unseen,
                "depth": depth,
                "k": k,
                "layer": layer,
                "layer_depth": states.relative_depth(layer),
                "in_window": layer in window,
                "headline": layer == headline_layer,
                "anchor_error": hub.alignment_error(
                    unseen, exp.anchors({unseen: layer}, "val")[unseen], anchor_consensus
                ),
                "prompt_error": hub.alignment_error(unseen, states.select(prompt_ids, layer), prompt_consensus),
                "prompts": len(prompt_ids),
            }
            for split in ("val", "test"):
                x, y, categories, _ = exp.hub_features(hub, unseen, layer, split)
                for (kind, seed), probe in probes.items():
                    rows.append(
                        {
                            **base,
                            "condition": "hub",
                            "split": split,
                            "probe": kind,
                            "seed": seed,
                            "n": cfg["ablation_n"],
                            **exp.metrics(probe.score(x), y, categories),
                        }
                    )
            pool_x, pool_y, pool_categories = exp.features(unseen, layer, "fewshot_pool")
            test_x, test_y, test_categories = exp.features(unseen, layer, "test")
            for kind in cfg["probes"]:
                ceiling = exp.fit_probe(kind, pool_x, pool_y, pool_categories)
                rows.append(
                    {
                        **base,
                        "condition": "native_ceiling",
                        "split": "test",
                        "probe": kind,
                        **exp.metrics(ceiling.score(test_x), test_y, test_categories),
                    }
                )
            print(f"fold {unseen}: layer {layer} done")
        return rows


def choices(rows: list[dict], primary: str) -> pd.DataFrame:
    """The layer each rule picks and its test score, per probe kind (seed-averaged). Label-free rules: headline (the
    layer the headline run used), anchor error and prompt error inside the pre-set window (d* ± 0.05) and over every
    layer. oracle picks on the unseen model's val labels, as an upper bound."""
    df = pd.DataFrame(rows)
    hub = df[df["condition"] == "hub"].groupby(["probe", "split", "layer"])[primary].mean().unstack("split")
    native = df[df["condition"] == "native_ceiling"].set_index(["probe", "layer"])[primary]
    per_layer = df.drop_duplicates("layer").set_index("layer")
    window = per_layer[per_layer["in_window"]]
    picks = {
        "headline": int(per_layer.index[per_layer["headline"]][0]),
        "anchor_error_window": int(window["anchor_error"].idxmin()),
        "anchor_error_all": int(per_layer["anchor_error"].idxmin()),
        "prompt_error_all": int(per_layer["prompt_error"].idxmin()),
        "prompt_error_window": int(window["prompt_error"].idxmin()),
    }
    out = []
    for kind in hub.index.get_level_values("probe").unique():
        scores = hub.loc[kind]
        rule_layers = {**picks, "oracle": int(scores["val"].idxmax())}
        for rule, layer in rule_layers.items():
            out.append(
                {
                    "unseen": per_layer["unseen"].iloc[0],
                    "probe": kind,
                    "rule": rule,
                    "layer": layer,
                    "layer_depth": per_layer.loc[layer, "layer_depth"],
                    f"test_{primary}": scores.loc[layer, "test"],
                    f"native_{primary}": native.loc[(kind, layer)],
                    "best_native": native.loc[kind].max(),
                }
            )
    return pd.DataFrame(out)


def main() -> None:
    """Diagnostic for the unseen-layer rule: per fold, the full curve over the unseen model's layers in the universal
    hub, at the depth and k the fold's headline run chose. Run after that headline run (U2 or U3b)."""
    parser = argparse.ArgumentParser(description="Unseen-layer curve: alignment errors vs. hub transfer, per layer")
    parser.add_argument("--behavior", choices=BEHAVIORS, required=True)
    parser.add_argument("--unseen", nargs="*", default=None, help="which models to hold out (default: every fold)")
    parser.add_argument("--anchors", type=int, default=5000, help="the universal hub's anchor count (as the headline)")
    args = parser.parse_args()
    setup = load_setup()
    experiment = EXPERIMENTS[args.behavior](
        setup, read_yaml(CONFIGS[args.behavior]), HubAnchors.universal(setup, args.anchors)
    )
    curve = UnseenLayerCurve(experiment)
    for seen, unseen in folds(setup.names, args.unseen):
        depth, k, headline_layer = headline(setup, args.behavior, unseen)
        print(f"fold {unseen}: depth {depth}, k {k}, headline unseen layer {headline_layer}")
        rows = curve.run_fold(seen, unseen, depth, k, headline_layer)
        write_csv(setup.path("results", f"unseen_layer_curve_{args.behavior}_{unseen}.csv"), rows)
        picked = choices(rows, experiment.primary)
        write_csv(setup.path("results", f"unseen_layer_choice_{args.behavior}_{unseen}.csv"), picked.to_dict("records"))
        print(picked.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
