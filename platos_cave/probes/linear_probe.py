from abc import ABC, abstractmethod

import numpy as np
import torch
from jaxtyping import Float, Int
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import Tensor


class Probe(ABC):
    @abstractmethod
    def fit(self, x: Float[Tensor, "n d"], y: Int[Tensor, "n"]) -> "Probe":
        """Fit on activations and integer labels (1 = positive behavior)."""

    @abstractmethod
    def score(self, x: Float[Tensor, "m d"]) -> Float[Tensor, "m"]:
        """Higher scores mean more likely positive."""

    @property
    @abstractmethod
    def direction(self) -> Float[Tensor, "d"]:
        """The probe's direction in input space, for comparing probes by cosine."""


class DiffMeansProbe(Probe):
    def fit(self, x: Float[Tensor, "n d"], y: Int[Tensor, "n"]) -> "DiffMeansProbe":
        """Direction = mean of positives minus mean of negatives; scores are measured from their midpoint."""
        positive, negative = x[y == 1].mean(0), x[y == 0].mean(0)
        self._direction = positive - negative
        self.midpoint = (positive + negative) / 2
        return self

    def score(self, x: Float[Tensor, "m d"]) -> Float[Tensor, "m"]:
        """Projection onto the direction, relative to the class midpoint."""
        return (x - self.midpoint) @ self._direction

    @property
    def direction(self) -> Float[Tensor, "d"]:
        return self._direction


class StratifiedDiffMeansProbe(DiffMeansProbe):
    def fit(self, x: Float[Tensor, "n d"], y: Int[Tensor, "n"], strata: list[str] | None = None) -> "DiffMeansProbe":
        """Difference of means taken inside each stratum, then averaged, weighted by the stratum's positive-negative
        pairs (strata with one class are skipped). Anything constant within a stratum cancels, so the direction
        cannot come from which stratum a row is in. With no stratum holding both classes the direction is zero
        (every score ties). `strata` is required."""
        if strata is None:
            raise ValueError("StratifiedDiffMeansProbe needs a stratum per row")
        direction, midpoint, weight = torch.zeros(x.shape[1]), torch.zeros(x.shape[1]), 0
        for stratum in set(strata):
            mask = torch.tensor([s == stratum for s in strata])
            positive, negative = x[mask & (y == 1)], x[mask & (y == 0)]
            pairs = len(positive) * len(negative)
            if pairs:
                direction += pairs * (positive.mean(0) - negative.mean(0))
                midpoint += pairs * (positive.mean(0) + negative.mean(0)) / 2
                weight += pairs
        self._direction = direction / max(weight, 1)
        self.midpoint = midpoint / weight if weight else x.mean(0)
        return self


class LogisticProbe(Probe):
    def __init__(self, c: float = 1.0, max_iter: int = 2000):
        """L2-regularized logistic regression on standardized features; also handles multiclass labels."""
        self.scaler = StandardScaler()
        self.model = LogisticRegression(C=c, max_iter=max_iter)

    def fit(self, x: Float[Tensor, "n d"], y: Int[Tensor, "n"]) -> "LogisticProbe":
        """Standardize features, then fit the classifier."""
        self.model.fit(self.scaler.fit_transform(x.numpy()), y.numpy())
        return self

    def score(self, x: Float[Tensor, "m d"]) -> Float[Tensor, "m"]:
        """Binary decision function (log-odds of the positive class)."""
        return torch.from_numpy(self.model.decision_function(self.scaler.transform(x.numpy()))).float()

    def predict(self, x: Float[Tensor, "m d"]) -> Int[Tensor, "m"]:
        """Predicted class per row (used for multiclass probes)."""
        return torch.from_numpy(self.model.predict(self.scaler.transform(x.numpy())))

    @property
    def direction(self) -> Float[Tensor, "d"]:
        # undo the standardization so the weights live in the original activation space
        return torch.from_numpy(self.model.coef_[0] / self.scaler.scale_).float()


def cosine(a: Float[Tensor, "d"], b: Float[Tensor, "d"]) -> float:
    """Cosine similarity between two directions."""
    return float(a @ b / (a.norm() * b.norm()))


def accuracy(predicted: Int[Tensor, "m"], labels: Int[Tensor, "m"]) -> float:
    """Fraction of exact matches."""
    return float(np.mean(predicted.numpy() == labels.numpy()))
