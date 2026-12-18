import numpy as np
from jaxtyping import Float, Int
from sklearn.metrics import roc_auc_score
from torch import Tensor


def auroc(scores: Float[Tensor, "n"], labels: Int[Tensor, "n"]) -> float:
    """Area under the ROC curve; NaN when only one class is present."""
    y = labels.numpy()
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores.numpy()))


def retention(value: float, native: float, chance: float) -> float:
    """Share of the native probe's above-chance performance that the transferred probe keeps."""
    return (value - chance) / (native - chance)


def threshold_at_fpr(negative_scores: Float[Tensor, "n"], fpr: float = 0.01) -> float:
    """Score threshold that flags at most `fpr` of known-negative examples."""
    return float(np.quantile(negative_scores.numpy(), 1 - fpr))


def recall_at(scores: Float[Tensor, "n"], labels: Int[Tensor, "n"], threshold: float) -> float:
    """Fraction of positives scoring above the threshold."""
    positives = scores[labels == 1]
    return float((positives > threshold).float().mean()) if len(positives) else float("nan")


def false_positive_rate_at(scores: Float[Tensor, "n"], labels: Int[Tensor, "n"], threshold: float) -> float:
    """Fraction of negatives scoring above the threshold."""
    negatives = scores[labels == 0]
    return float((negatives > threshold).float().mean()) if len(negatives) else float("nan")


def balanced_accuracy_at(scores: Float[Tensor, "n"], labels: Int[Tensor, "n"], threshold: float) -> float:
    """Mean of recall on positives and specificity on negatives at a fixed threshold."""
    return (recall_at(scores, labels, threshold) + 1 - false_positive_rate_at(scores, labels, threshold)) / 2


def bootstrap_auroc_ci(
    scores: Float[Tensor, "n"], labels: Int[Tensor, "n"], n_boot: int = 1000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for AUROC."""
    rng = np.random.default_rng(seed)
    s, y = scores.numpy(), labels.numpy()
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            values.append(roc_auc_score(y[idx], s[idx]))
    tail = (1 - level) / 2 * 100
    return float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail))
