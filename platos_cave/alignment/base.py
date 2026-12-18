from abc import ABC, abstractmethod

from jaxtyping import Float
from torch import Tensor


class AlignmentMap(ABC):
    @abstractmethod
    def fit(self, source: Float[Tensor, "n ds"], target: Float[Tensor, "n dt"]) -> "AlignmentMap":
        """Fit the map from paired rows of source and target activations."""

    @abstractmethod
    def transform(self, x: Float[Tensor, "m ds"]) -> Float[Tensor, "m dt"]:
        """Map source-space rows into the target space."""

    def inverse(self, y: Float[Tensor, "m dt"]) -> Float[Tensor, "m ds"]:
        """Map target-space rows back into the source space (only for invertible maps)."""
        raise NotImplementedError(f"{type(self).__name__} is not invertible")
