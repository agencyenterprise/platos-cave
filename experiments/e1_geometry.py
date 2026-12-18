import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from experiments.common import build_hub, fold_args, folds, load_setup, mmlu_split_ids, write_csv
from platos_cave.alignment.hub import SharedSpace
from platos_cave.alignment.procrustes import PCAReducer
from platos_cave.io import read_yaml

SPLIT_SIZE = 2000  # same number of questions per split, so matching accuracy has the same chance level (1/2000)


def matching_accuracy(a: Float[Tensor, "n k"], b: Float[Tensor, "n k"]) -> float:
    """Share of questions whose nearest point (cosine, after centering) among b's questions is the same question."""
    a_unit = F.normalize(a - a.mean(0), dim=1)
    b_unit = F.normalize(b - b.mean(0), dim=1)
    return float(((a_unit @ b_unit.T).argmax(1) == torch.arange(len(a))).float().mean())


def relative_distance(a: Float[Tensor, "n k"], b: Float[Tensor, "n k"], center: Float[Tensor, "k"]) -> float:
    """Distance between the same questions' hub points, relative to the clouds' size (0 means identical)."""
    a, b = a - center, b - center
    return float(2 * (a - b).norm() / (a.norm() + b.norm()))


def pair_rows(hub: SharedSpace, x: dict[str, Float[Tensor, "n d"]], unseen: str) -> list[dict]:
    """For each pair of models, how closely the same questions land in the hub."""
    mapped = {name: hub.to_hub(name, states) for name, states in x.items()}
    center = hub.mean.mean(0)
    names = list(mapped)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            top1 = (matching_accuracy(mapped[a], mapped[b]) + matching_accuracy(mapped[b], mapped[a])) / 2
            rows.append(
                {
                    "model": a,
                    "other": b,
                    "pair": "seen-unseen" if unseen in (a, b) else "seen-seen",
                    "top1": top1,
                    "relative_distance": relative_distance(mapped[a], mapped[b], center),
                }
            )
    return rows


def main() -> None:
    """E1 geometry: do the same MMLU questions land in the same place in the hub, for anchors and held-out questions?"""
    args = fold_args("E1 geometry: question-level agreement in the hub", "configs/e1.yaml")
    setup, cfg = load_setup(), read_yaml(args.config)
    caches = {name: setup.cache.load(name, "mmlu") for name in setup.names}
    split_ids = mmlu_split_ids(setup)
    compared = {"anchor": split_ids["anchor"][:SPLIT_SIZE], "test": split_ids["test"][:SPLIT_SIZE]}

    for seen, unseen in folds(setup.names, args.unseen):
        rows = []
        for depth in cfg["depths"]:
            layers = {n: caches[n].nearest_layer(depth) for n in setup.names}
            x = {n: {s: caches[n].select(ids, layers[n]) for s, ids in split_ids.items()} for n in setup.names}
            reducers = {n: PCAReducer(max(cfg["ks"])).fit(x[n]["anchor"]) for n in setup.names}
            for k in cfg["ks"]:
                for map_type in cfg["maps"]:
                    hub = build_hub(
                        {n: x[n]["anchor"] for n in setup.names},
                        {n: x[n]["val"] for n in setup.names},
                        seen,
                        unseen,
                        k,
                        map_type,
                        reducers,
                        cfg["ridge_alphas"],
                    )
                    base = {"unseen": unseen, "depth": depth, "k": hub.k, "map": map_type}
                    for split, ids in compared.items():
                        states = {n: caches[n].select(ids, layers[n]) for n in setup.names}
                        rows += [{**base, "split": split, **row} for row in pair_rows(hub, states, unseen)]
            print(f"fold {unseen}: depth {depth} done ({len(rows)} rows)")
        write_csv(setup.path("results", args.output or f"e1_geometry_{unseen}.csv"), rows)


if __name__ == "__main__":
    main()
