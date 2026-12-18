import torch
from jaxtyping import Float
from torch import Tensor

from platos_cave.alignment.base import AlignmentMap


class RidgeMap(AlignmentMap):
    def __init__(self, alpha: float = 0.0):
        """Unconstrained linear map fit by ridge regression; alpha = 0 is ordinary least squares."""
        self.alpha = alpha

    def fit(self, source: Float[Tensor, "n ds"], target: Float[Tensor, "n dt"]) -> "RidgeMap":
        """Closed-form ridge solution on centered data."""
        self.mu_source, self.mu_target = source.mean(0), target.mean(0)
        xc, yc = source - self.mu_source, target - self.mu_target
        if self.alpha == 0:
            self.weights: Float[Tensor, "ds dt"] = torch.linalg.lstsq(xc, yc).solution
        else:
            gram = xc.T @ xc + self.alpha * torch.eye(xc.shape[1], dtype=xc.dtype)
            self.weights = torch.linalg.solve(gram, xc.T @ yc)
        return self

    def transform(self, x: Float[Tensor, "m ds"]) -> Float[Tensor, "m dt"]:
        """Apply the linear map and add back the target mean."""
        return (x - self.mu_source) @ self.weights + self.mu_target

    @classmethod
    def select(
        cls,
        source: Float[Tensor, "n ds"],
        target: Float[Tensor, "n dt"],
        source_val: Float[Tensor, "v ds"],
        target_val: Float[Tensor, "v dt"],
        alphas: list[float],
    ) -> "RidgeMap":
        """Pick alpha by held-out reconstruction error (no behavior labels), then return that fitted map."""
        best, best_error = None, float("inf")
        for alpha in alphas:
            candidate = cls(alpha).fit(source, target)
            error = float((candidate.transform(source_val) - target_val).norm() / target_val.norm())
            if error < best_error:
                best, best_error = candidate, error
        return best
