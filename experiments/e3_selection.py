from pathlib import Path

import pandas as pd
from jaxtyping import Float, Int
from torch import Tensor

from experiments.common import (
    HubAnchors,
    LabeledPrompts,
    Setup,
    fold_args,
    folds,
    load_labels,
    load_prompts,
    load_setup,
    result_name,
    select_depth_and_k,
    write_csv,
)
from platos_cave.io import read_yaml


class RefusalFeatures:
    def __init__(self, setup: Setup, names: list[str]):
        """Each model's labeled refusal prompts and cached refusal activations, loaded once."""
        prompts = load_prompts(setup)
        self.data = {n: LabeledPrompts(prompts, load_labels(setup, n)) for n in names}
        self.refusal = {n: setup.cache.load(n, "refusal") for n in names}

    def __call__(self, name: str, layer: int, split: str) -> tuple[Float[Tensor, "n d"], Int[Tensor, "n"], list[str]]:
        """A model's labeled refusal prompts in one split: raw activations at `layer`, labels and categories."""
        ids, y, categories = self.data[name].split(split)
        return self.refusal[name].select(ids, layer), y, categories


def check_against_e3(path: Path, unseen: str, depth: float, k: int) -> None:
    """Print whether this selection matches the depth and k the fold's E3 run used, if that run has finished."""
    if not path.exists():
        print(f"fold {unseen}: no E3 results at {path} to compare against")
        return
    chosen = pd.read_csv(path).query("condition == 'hub'").iloc[0]
    e3 = (float(chosen["depth"]), int(chosen["k"]))
    print(f"fold {unseen}: E3 used depth {e3[0]}, k {e3[1]} -> {'MATCH' if e3 == (depth, k) else 'MISMATCH'}")


def main() -> None:
    """Rerun only E3's depth/k selection and write its full grid, without rerunning the rest of E3."""
    args = fold_args("E3 depth/k selection grid", "configs/e3.yaml", hub="mmlu")
    setup, cfg = load_setup(), read_yaml(args.config)
    hub_anchors = HubAnchors.load(setup, args.hub, args.anchors)
    features = RefusalFeatures(setup, setup.names)
    for seen, unseen in folds(setup.names, args.unseen):
        (depth, k), grid = select_depth_and_k(
            hub_anchors, seen, features, cfg["depths"], cfg["ks"], cfg["selection_probe"]
        )
        grid = [{"hub": hub_anchors.name, "unseen": unseen, **row} for row in grid]
        write_csv(setup.path("results", result_name("e3_selection", args.hub, unseen)), grid)

        pooled = pd.DataFrame(grid).query("model == 'pooled'")
        print(f"fold {unseen}: pooled seen-model val AUROC by depth (rows) and k (columns)")
        print(pooled.pivot_table(index="depth", columns="k", values="auroc_all").round(3).to_string())
        print(f"fold {unseen}: selected depth {depth}, k {k}")
        check_against_e3(setup.path("results", result_name("e3_universal_refusal", args.hub, unseen)), unseen, depth, k)


if __name__ == "__main__":
    main()
