import torch
from jaxtyping import Float
from torch import Tensor

from platos_cave.probes.linear_probe import DiffMeansProbe, LogisticProbe


class PersonaPairProbe:
    def __init__(self, kind: str = "diff_means"):
        """RepE-style baseline: the same prompts under a positive and a negative persona, no behavior labels."""
        self.probe = DiffMeansProbe() if kind == "diff_means" else LogisticProbe()

    def fit(self, positive: Float[Tensor, "n d"], negative: Float[Tensor, "n d"]) -> "PersonaPairProbe":
        """Fit on persona-paired activations: positive-persona rows are class 1, negative-persona rows class 0."""
        x = torch.cat([positive, negative])
        y = torch.cat([torch.ones(len(positive)), torch.zeros(len(negative))]).long()
        self.probe.fit(x, y)
        return self

    def score(self, x: Float[Tensor, "m d"]) -> Float[Tensor, "m"]:
        """Score new activations with the persona direction."""
        return self.probe.score(x)


class InputCategoryProbe(DiffMeansProbe):
    """Arditi-style baseline: difference of means between harmful and harmless prompts (input category, not behavior)."""
