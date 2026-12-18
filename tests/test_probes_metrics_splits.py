import math

import torch

from platos_cave.activations.cache import CachedActivations
from platos_cave.data.splits import FewShotSampler, PromptSplitter
from platos_cave.evaluation.metrics import (
    auroc,
    bootstrap_auroc_ci,
    recall_at,
    retention,
    threshold_at_fpr,
)
from platos_cave.probes.contrastive import PersonaPairProbe
from platos_cave.probes.linear_probe import DiffMeansProbe, LogisticProbe, cosine


def separable_data(n: int = 400, d: int = 20, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Two Gaussian classes shifted along the first axis."""
    generator = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 2, (n,), generator=generator)
    x = torch.randn(n, d, generator=generator)
    x[:, 0] += 3.0 * y
    return x, y


def test_probes_separate_shifted_classes_and_agree_on_direction():
    x, y = separable_data()
    diff, logistic = DiffMeansProbe().fit(x, y), LogisticProbe().fit(x, y)
    assert auroc(diff.score(x), y) > 0.95
    assert auroc(logistic.score(x), y) > 0.95
    assert cosine(diff.direction, logistic.direction) > 0.8


def test_persona_probe_scores_positive_persona_higher():
    base = torch.randn(100, 10)
    shift = torch.zeros(10)
    shift[3] = 2.0
    probe = PersonaPairProbe().fit(base + shift, base)
    assert (probe.score(base + shift) > probe.score(base)).all()


def test_metrics():
    assert math.isnan(auroc(torch.tensor([0.1, 0.2]), torch.tensor([1, 1])))
    negatives = torch.arange(1000).float()
    threshold = threshold_at_fpr(negatives, 0.01)
    assert (negatives > threshold).float().mean() <= 0.011
    assert recall_at(torch.tensor([5.0, 0.0]), torch.tensor([1, 1]), 1.0) == 0.5
    assert retention(0.5, 0.9, 0.5) == 0.0
    x, y = separable_data()
    low, high = bootstrap_auroc_ci(x[:, 0], y, n_boot=200)
    assert low <= auroc(x[:, 0], y) <= high


def test_splitter_is_deterministic_and_stratified():
    ids = [f"p{i}" for i in range(1000)]
    strata = ["a" if i % 4 else "b" for i in range(1000)]
    splitter = PromptSplitter({"pool": 0.5, "val": 0.15, "test": 0.35}, seed=0)
    first, second = splitter.assign(ids, strata), splitter.assign(list(reversed(ids)), list(reversed(strata)))
    assert first == second
    b_test = sum(1 for i, s in zip(ids, strata) if s == "b" and first[i] == "test")
    assert abs(b_test - 0.35 * 250) <= 1


def test_fewshot_sampler_balances_classes_and_strata():
    ids = [f"p{i}" for i in range(200)]
    labels = [i % 2 for i in range(200)]
    strata = ["harmful" if i < 100 else "borderline" for i in range(200)]
    chosen = FewShotSampler(seed=1).sample(ids, labels, strata, n=8)
    by_id = dict(zip(ids, zip(labels, strata)))
    assert sum(by_id[i][0] for i in chosen) == 8 and len(chosen) == 16
    assert sum(by_id[i][1] == "harmful" for i in chosen) == 8


def test_cached_activations_select_and_depth():
    states = torch.arange(3 * 2 * 4).reshape(3, 2, 4).to(torch.bfloat16)
    cached = CachedActivations(states, layers=[1, 3], ids=["a", "b", "c"], num_layers=4)
    assert cached.select(["c", "a"], 3).tolist() == [states[2, 1].float().tolist(), states[0, 1].float().tolist()]
    assert cached.nearest_layer(0.9) == 3
    assert cached.layers_within(0.5, 0.01) == [1]
    kept = cached.subset(["c", "a"])
    assert kept.ids == ["c", "a"] and kept.states.shape == (2, 2, 4)
    assert kept.select(["a"], 1).tolist() == cached.select(["a"], 1).tolist()
