import torch

from experiments.common import HubAnchors, select_depth_and_k
from platos_cave.activations.cache import CachedActivations

MODELS = ["a", "b", "c"]
NUM_LAYERS, D, SIGNAL_LAYER = 4, 8, 1  # relative depths (layer + 1) / 4 = 0.25, 0.5, 0.75, 1.0


def rotations(seed: int) -> dict[tuple[str, int], torch.Tensor]:
    """A different random rotation for every (model, layer): the models agree only up to rotation."""
    generator = torch.Generator().manual_seed(seed)
    return {
        (m, layer): torch.linalg.qr(torch.randn(D, D, generator=generator))[0]
        for m in MODELS
        for layer in range(NUM_LAYERS)
    }


def test_selects_the_depth_carrying_the_behavior_and_logs_the_grid():
    generator = torch.Generator().manual_seed(0)
    rotate = rotations(1)
    # shared anchor latents with distinct variances, so PCA axes are well defined
    latents = torch.randn(300, D, generator=generator) * torch.linspace(3, 1, D)
    ids = [str(i) for i in range(300)]
    caches = {
        m: CachedActivations(
            torch.stack([latents @ rotate[m, layer] for layer in range(NUM_LAYERS)], dim=1),
            list(range(NUM_LAYERS)),
            ids,
            NUM_LAYERS,
        )
        for m in MODELS
    }
    anchors = HubAnchors("test", caches, {"fit": ids})

    def features(model: str, layer: int, split: str):
        """Labeled prompts whose label shows up along a shared latent axis only at SIGNAL_LAYER."""
        g = torch.Generator().manual_seed(100 * MODELS.index(model) + 10 * layer + (split == "val"))
        y = torch.arange(200) % 2
        x = torch.randn(200, D, generator=g)
        if layer == SIGNAL_LAYER:
            x[:, 0] += 3.0 * y
        return x @ rotate[model, layer], y, ["harmful"] * 200

    (depth, k), grid = select_depth_and_k(anchors, MODELS, features, [0.25, 0.5, 0.75], [4, 8])

    assert depth == 0.5 and k in (4, 8)
    assert len(grid) == 3 * 2 * (1 + len(MODELS))  # per candidate: one pooled row and one row per seen model
    selected = [row for row in grid if row["selected"]]
    assert {(row["depth"], row["k"]) for row in selected} == {(depth, k)}
    assert {row["model"] for row in selected} == {"pooled", *MODELS}
    assert all(row["layer"] == SIGNAL_LAYER for row in selected if row["model"] != "pooled")
    pooled = {(row["depth"], row["k"]): row["auroc_all"] for row in grid if row["model"] == "pooled"}
    assert pooled[depth, k] > 0.9
    assert all(abs(score - 0.5) < 0.15 for (d, _), score in pooled.items() if d != 0.5)
