import torch
from jaxtyping import Float
from torch import Tensor

from platos_cave.alignment.base import AlignmentMap
from platos_cave.alignment.procrustes import PCAReducer, ProcrustesMap


class SharedSpace:
    def __init__(self, k: int, max_iter: int = 50, tol: float = 1e-6):
        """A k-dimensional hub that several models are mapped into, fit by generalized Procrustes on shared anchors."""
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.reducers: dict[str, PCAReducer] = {}
        self.maps: dict[str, AlignmentMap] = {}
        self.mean: Float[Tensor, "n k"] | None = None

    def _reduce(self, name: str, anchors: Float[Tensor, "n d"], reducer: PCAReducer | None) -> Float[Tensor, "n k"]:
        """Store (or fit) the model's PCA reducer and return its reduced anchors."""
        self.reducers[name] = reducer.truncated(self.k) if reducer is not None else PCAReducer(self.k).fit(anchors)
        return self.reducers[name].transform(anchors)

    def fit(
        self, anchors: dict[str, Float[Tensor, "n d"]], reducers: dict[str, PCAReducer] | None = None
    ) -> "SharedSpace":
        """Alternate between rotating every model onto the current mean and recomputing the mean, until it settles.

        Every model's anchors must be the same inputs in the same row order.
        """
        reducers = reducers or {}
        reduced = {name: self._reduce(name, x, reducers.get(name)) for name, x in anchors.items()}
        self.k = min(z.shape[1] for z in reduced.values())
        reduced = {name: z[:, : self.k] for name, z in reduced.items()}

        mean = next(iter(reduced.values()))
        for _ in range(self.max_iter):
            maps = {name: ProcrustesMap().fit(z, mean) for name, z in reduced.items()}
            new_mean = torch.stack([maps[name].transform(z) for name, z in reduced.items()]).mean(0)
            # averaging rotated copies shrinks the mean a little each round; rescale to keep its size fixed
            new_mean = new_mean * (mean.norm() / new_mean.norm())
            shift = float((new_mean - mean).norm() / mean.norm())
            mean = new_mean
            if shift < self.tol:
                break
        self.mean = mean
        self.maps = {name: ProcrustesMap().fit(z, mean) for name, z in reduced.items()}
        return self

    def register(
        self,
        name: str,
        anchors: Float[Tensor, "n d"],
        alignment: AlignmentMap | None = None,
        reducer: PCAReducer | None = None,
    ) -> "SharedSpace":
        """Map a model into the fixed hub from its anchors (same rows as the hub fit). The hub is not refit."""
        reduced = self._reduce(name, anchors, reducer)[:, : self.k]
        self.maps[name] = (alignment or ProcrustesMap()).fit(reduced, self.mean)
        return self

    def to_hub(self, name: str, x: Float[Tensor, "m d"]) -> Float[Tensor, "m k"]:
        """Map a model's raw activations into hub coordinates."""
        return self.maps[name].transform(self.reducers[name].transform(x)[:, : self.k])

    def consensus(self, xs: dict[str, Float[Tensor, "m d"]]) -> Float[Tensor, "m k"]:
        """Average hub position of the same inputs across several already-mapped models."""
        return torch.stack([self.to_hub(name, x) for name, x in xs.items()]).mean(0)

    def alignment_error(self, name: str, x: Float[Tensor, "m d"], consensus: Float[Tensor, "m k"]) -> float:
        """Relative distance between a model's mapped held-out anchors and the other models' consensus."""
        return float((self.to_hub(name, x) - consensus).norm() / consensus.norm())
