import torch
from jaxtyping import Float
from torch import Tensor

from platos_cave.alignment.base import AlignmentMap


class RandomOrthogonalMap(AlignmentMap):
    def __init__(self, seed: int = 0):
        """Negative control: a random rotation with the same centering and scale a Procrustes map would use."""
        self.seed = seed

    def fit(self, source: Float[Tensor, "n ds"], target: Float[Tensor, "n dt"]) -> "RandomOrthogonalMap":
        """Ignore the pairing; only take means, scale and a random semi-orthogonal matrix."""
        self.mu_source, self.mu_target = source.mean(0), target.mean(0)
        self.scale = float((target - self.mu_target).norm() / (source - self.mu_source).norm())
        generator = torch.Generator().manual_seed(self.seed)
        gaussian = torch.randn(source.shape[1], target.shape[1], generator=generator, dtype=source.dtype)
        u, _, vt = torch.linalg.svd(gaussian, full_matrices=False)
        self.rotation = u @ vt
        return self

    def transform(self, x: Float[Tensor, "m ds"]) -> Float[Tensor, "m dt"]:
        """Center, randomly rotate, scale and shift."""
        return self.scale * (x - self.mu_source) @ self.rotation + self.mu_target


class IdentityMap(AlignmentMap):
    def fit(self, source: Float[Tensor, "n ds"], target: Float[Tensor, "n dt"]) -> "IdentityMap":
        """Negative control: treat PCA coordinates of different models as if they were already aligned."""
        assert source.shape[1] == target.shape[1], "identity control needs matching dimensions"
        self.mu_source, self.mu_target = source.mean(0), target.mean(0)
        self.scale = float((target - self.mu_target).norm() / (source - self.mu_source).norm())
        return self

    def transform(self, x: Float[Tensor, "m ds"]) -> Float[Tensor, "m dt"]:
        """Recenter and rescale without rotating."""
        return self.scale * (x - self.mu_source) + self.mu_target
