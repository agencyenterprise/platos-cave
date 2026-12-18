import torch
from jaxtyping import Float
from torch import Tensor

from platos_cave.alignment.base import AlignmentMap


class PCAReducer:
    def __init__(self, k: int):
        """Projects activations onto their top-k principal components."""
        self.k = k
        self.mean: Float[Tensor, "d"] | None = None
        self.components: Float[Tensor, "d k"] | None = None

    def fit(self, x: Float[Tensor, "n d"]) -> "PCAReducer":
        """Fit the mean and top-k components. k is capped at min(n - 1, d)."""
        self.mean = x.mean(0)
        _, _, vt = torch.linalg.svd(x - self.mean, full_matrices=False)
        self.k = min(self.k, x.shape[0] - 1, x.shape[1])
        self.components = vt[: self.k].T
        return self

    def truncated(self, k: int) -> "PCAReducer":
        """A reducer that keeps only the first k of this reducer's components (no refit)."""
        reducer = PCAReducer(min(k, self.k))
        reducer.mean, reducer.components = self.mean, self.components[:, : reducer.k]
        return reducer

    def transform(self, x: Float[Tensor, "m d"]) -> Float[Tensor, "m k"]:
        """Project rows onto the components."""
        return (x - self.mean) @ self.components

    def explained_fraction(self, direction: Float[Tensor, "d"]) -> float:
        """Fraction of a direction's squared norm that lies inside the kept components."""
        return float((direction @ self.components).norm() ** 2 / direction.norm() ** 2)

    def state_dict(self) -> dict[str, Tensor]:
        """Tensors needed to rebuild the reducer (copied, so a view never drags its whole SVD into the file)."""
        return {"mean": self.mean.clone(), "components": self.components.contiguous().clone()}

    @classmethod
    def from_state_dict(cls, state: dict[str, Tensor]) -> "PCAReducer":
        """Rebuild a fitted reducer from `state_dict`."""
        reducer = cls(state["components"].shape[1])
        reducer.mean, reducer.components = state["mean"], state["components"]
        return reducer


class ProcrustesMap(AlignmentMap):
    def __init__(self, scale: bool = True):
        """Centered orthogonal (or semi-orthogonal) map with one global scale, fit in closed form."""
        self.use_scale = scale

    def fit(self, source: Float[Tensor, "n ds"], target: Float[Tensor, "n dt"]) -> "ProcrustesMap":
        """Solve min ||s (X - mu_x) R - (Y - mu_y)||_F over orthogonal R via one SVD."""
        self.mu_source, self.mu_target = source.mean(0), target.mean(0)
        xc, yc = source - self.mu_source, target - self.mu_target
        u, _, vt = torch.linalg.svd(xc.T @ yc, full_matrices=False)
        self.rotation: Float[Tensor, "ds dt"] = u @ vt
        self.scale = float(yc.norm() / xc.norm()) if self.use_scale else 1.0
        return self

    def transform(self, x: Float[Tensor, "m ds"]) -> Float[Tensor, "m dt"]:
        """Center, rotate, scale, and shift into the target space."""
        return self.scale * (x - self.mu_source) @ self.rotation + self.mu_target

    def inverse(self, y: Float[Tensor, "m dt"]) -> Float[Tensor, "m ds"]:
        """Exact inverse when the source and target dimensions match."""
        return (y - self.mu_target) @ self.rotation.T / self.scale + self.mu_source

    def state_dict(self) -> dict[str, Tensor | float]:
        """Tensors and scale needed to rebuild the fitted map."""
        return {
            "mu_source": self.mu_source.clone(),
            "mu_target": self.mu_target.clone(),
            "rotation": self.rotation.contiguous().clone(),
            "scale": self.scale,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Tensor | float]) -> "ProcrustesMap":
        """Rebuild a fitted map from `state_dict`."""
        fitted = cls()
        fitted.mu_source, fitted.mu_target = state["mu_source"], state["mu_target"]
        fitted.rotation, fitted.scale = state["rotation"], float(state["scale"])
        return fitted
