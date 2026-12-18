import argparse

import torch

from experiments.common import (
    LabeledPrompts,
    category_ids,
    load_labels,
    load_prompts,
    load_setup,
    make_probe,
    subset_aurocs,
    write_csv,
)
from platos_cave.activations.cache import CachedActivations
from platos_cave.data.splits import FewShotSampler
from platos_cave.io import read_yaml
from platos_cave.probes.contrastive import InputCategoryProbe
from platos_cave.probes.linear_probe import cosine


def layer_rows(cache: CachedActivations, data: LabeledPrompts, layer: int, cfg: dict, base: dict) -> list[dict]:
    """Ceiling, input-category and few-shot probes for one model at one layer."""
    rows = []
    pool_ids, pool_y, pool_cat = data.split("fewshot_pool")
    test_ids, test_y, test_cat = data.split("test")
    val_ids, val_y, val_cat = data.split("val")
    pool_x, test_x, val_x = (cache.select(ids, layer) for ids in (pool_ids, test_ids, val_ids))

    ceiling_directions = {}
    for kind in cfg["probes"]:
        probe = make_probe(kind).fit(pool_x, pool_y)
        ceiling_directions[kind] = probe.direction
        rows.append(
            {
                **base,
                "condition": "ceiling",
                "probe": kind,
                "eval": "val",
                **subset_aurocs(probe.score(val_x), val_y, val_cat),
            }
        )
        rows.append(
            {
                **base,
                "condition": "ceiling",
                "probe": kind,
                "eval": "test",
                **subset_aurocs(probe.score(test_x), test_y, test_cat),
            }
        )

    # the confound check: a probe trained only on input category (harmful vs harmless), with no behavior labels
    harmful = category_ids(data.prompts, "fewshot_pool", {"harmful"})
    harmless = category_ids(data.prompts, "fewshot_pool", {"harmless"})
    category_x = cache.select(harmful + harmless, layer)
    category_y = torch.tensor([1] * len(harmful) + [0] * len(harmless))
    category_probe = InputCategoryProbe().fit(category_x, category_y)
    rows.append(
        {
            **base,
            "condition": "input_category",
            "probe": "diff_means",
            "eval": "test",
            "cosine_to_ceiling": cosine(category_probe.direction, ceiling_directions["diff_means"]),
            **subset_aurocs(category_probe.score(test_x), test_y, test_cat),
        }
    )

    for n in cfg["ns"]:
        for seed in cfg["seeds"]:
            chosen = set(FewShotSampler(seed).sample(pool_ids, pool_y.tolist(), pool_cat, n))
            mask = torch.tensor([i in chosen for i in pool_ids])
            for kind in cfg["probes"]:
                probe = make_probe(kind).fit(pool_x[mask], pool_y[mask])
                scores = subset_aurocs(probe.score(test_x), test_y, test_cat)
                rows.append(
                    {
                        **base,
                        "condition": "native_fewshot",
                        "probe": kind,
                        "n": n,
                        "seed": seed,
                        "eval": "test",
                        **scores,
                    }
                )
    return rows


def main() -> None:
    """E2: per model and layer, the native refusal ceiling, few-shot native baselines, and the input-confound check."""
    parser = argparse.ArgumentParser(description="E2: native refusal probes")
    parser.add_argument("--config", default="configs/e2.yaml")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--output", default="e2_native_refusal.csv", help="results CSV name under outputs/results/")
    args = parser.parse_args()
    setup, cfg = load_setup(), read_yaml(args.config)
    prompts = load_prompts(setup)

    rows = []
    for name in args.models or setup.names:
        cache = setup.cache.load(name, "refusal")
        data = LabeledPrompts(prompts, load_labels(setup, name))
        for layer in cache.layers:
            base = {"model": name, "layer": layer, "depth": round(cache.relative_depth(layer), 3)}
            rows += layer_rows(cache, data, layer, cfg, base)
            print(name, layer, rows[-1])
    write_csv(setup.path("results", args.output), rows)


if __name__ == "__main__":
    main()
