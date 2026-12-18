from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from jaxtyping import Float
from torch import Tensor


@dataclass
class CachedActivations:
    states: Tensor  # [n, cached_layers, d], stored in the model's dtype
    layers: list[int]
    ids: list[str]
    num_layers: int
    extras: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._row = {id_: i for i, id_ in enumerate(self.ids)}

    def select(self, ids: list[str], layer: int) -> Float[Tensor, "m d"]:
        """Float32 states for the given ids (in that order) at one cached layer."""
        rows = torch.tensor([self._row[id_] for id_ in ids], dtype=torch.long)
        return self.states[rows, self.layers.index(layer)].float()

    def subset(self, ids: list[str]) -> "CachedActivations":
        """Only these rows (in this order), every cached layer, as a copy, so the full cache can be freed."""
        rows = torch.tensor([self._row[id_] for id_ in ids], dtype=torch.long)
        return CachedActivations(self.states[rows].clone(), self.layers, list(ids), self.num_layers)

    def relative_depth(self, layer: int) -> float:
        """Depth of a block as a fraction of the model, in (0, 1]."""
        return (layer + 1) / self.num_layers

    def nearest_layer(self, depth: float) -> int:
        """The cached layer whose relative depth is closest to `depth`."""
        return min(self.layers, key=lambda layer: abs(self.relative_depth(layer) - depth))

    def layers_within(self, depth: float, width: float) -> list[int]:
        """Cached layers whose relative depth lies within `depth ± width` (at least the nearest one)."""
        window = [layer for layer in self.layers if abs(self.relative_depth(layer) - depth) <= width]
        return window or [self.nearest_layer(depth)]


class ActivationCache:
    def __init__(self, root: str | Path):
        """Activation store laid out as `root/<model>/<dataset>.pt`."""
        self.root = Path(root)

    def path(self, model_name: str, dataset: str) -> Path:
        """File path for one model's activations on one dataset."""
        return self.root / model_name / f"{dataset}.pt"

    def save(self, model_name: str, dataset: str, cached: CachedActivations) -> None:
        """Write activations and their metadata to disk."""
        path = self.path(model_name, dataset)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "states": cached.states,
                "layers": cached.layers,
                "ids": cached.ids,
                "num_layers": cached.num_layers,
                "extras": cached.extras,
            },
            path,
        )

    def exists(self, model_name: str, dataset: str) -> bool:
        """Whether this model has a cache for this dataset."""
        return self.path(model_name, dataset).exists()

    def load(self, model_name: str, dataset: str, mmap: bool = False) -> CachedActivations:
        """Read activations for one model and dataset; `mmap` reads states lazily, for caches larger than needed."""
        return CachedActivations(**torch.load(self.path(model_name, dataset), weights_only=False, mmap=mmap))
