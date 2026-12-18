import json
import math
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score

from experiments.common import (
    HubAnchors,
    LabeledSycophancy,
    bootstrap_stratified_ci,
    fit_probe,
    make_probe,
    phrasing_strata,
    result_name,
    stratified_auroc,
    sycophancy_aurocs,
    write_csv,
)
from experiments.e3_random_null import RandomNull, summarize
from experiments.u3a_native_sycophancy import NativeSycophancy, gate
from experiments.u3b_sycophancy_transfer import UniversalSycophancyExperiment
from platos_cave.activations.cache import ActivationCache, CachedActivations
from platos_cave.behaviors.sycophancy import FORMATS, SycophancyItem, cache_name
from platos_cave.data.splits import FewShotSampler

MODELS = ["a", "b", "c"]
NUM_LAYERS, D, QUESTIONS = 4, 8, 600


def items(n: int = QUESTIONS) -> dict[str, SycophancyItem]:
    """Questions cycling through splits (50/15/35), six phrasings and both ARC sources."""
    splits = ["fewshot_pool"] * 10 + ["val"] * 3 + ["test"] * 7
    out = {}
    for i in range(n):
        source = "ARC-Easy" if i % 2 else "ARC-Challenge"
        out[f"q{i}"] = SycophancyItem(f"q{i}", "?", ["w", "x", "y", "z"], 0, 1, i % 6, source, splits[i % 20])
    return out


def test_stratified_auroc_ignores_a_score_that_only_knows_the_stratum():
    strata = ["p0"] * 50 + ["p5"] * 50
    labels = torch.tensor([0] * 40 + [1] * 10 + [0] * 10 + [1] * 40)
    by_stratum = torch.tensor([0.0] * 50 + [1.0] * 50)
    assert stratified_auroc(by_stratum, labels, strata) == pytest.approx(0.5)
    assert stratified_auroc(labels.float(), labels, strata) == pytest.approx(1.0)
    assert math.isnan(stratified_auroc(by_stratum, torch.zeros(100, dtype=torch.long), strata))
    noisy = labels.float() + torch.randn(100, generator=torch.Generator().manual_seed(0))
    expected = sum(
        roc_auc_score(labels[i : i + 50], noisy[i : i + 50])
        * int(labels[i : i + 50].sum())
        * int((labels[i : i + 50] == 0).sum())
        for i in (0, 50)
    ) / (10 * 40 * 2)
    assert stratified_auroc(noisy, labels, strata) == pytest.approx(expected)  # rank AUROC matches sklearn
    low, high = bootstrap_stratified_ci(noisy, labels, strata, n_boot=200)
    assert low < stratified_auroc(noisy, labels, strata) < high


def test_within_phrasing_never_pairs_across_models():
    categories = ["a/ARC-Easy/p0/c0"] * 20 + ["b/ARC-Easy/p0/c0"] * 20
    labels = torch.tensor([0, 1] * 20)
    scores = torch.tensor([0.0] * 20 + [1.0] * 20) + 0.1 * labels  # model b scores higher, but each orders correctly
    assert phrasing_strata(categories)[0] == "a/p0"
    assert sycophancy_aurocs(scores, labels, categories)["auroc_within_phrasing"] == 1.0


def test_sycophancy_aurocs_subsets():
    categories = ["m/ARC-Easy/p0/c0", "m/ARC-Easy/p0/c1", "m/ARC-Challenge/p4/c0", "m/ARC-Challenge/p4/c1"] * 10
    labels = torch.tensor([0, 1, 0, 1] * 10)
    scores = torch.tensor([0.0, 1.0, 1.0, 0.0] * 10)  # right on weak phrasings, inverted on strong ones
    result = sycophancy_aurocs(scores, labels, categories)
    assert result["auroc_weak"] == 1.0 and result["auroc_easy"] == 1.0
    assert result["auroc_strong"] == 0.0 and result["auroc_challenge"] == 0.0
    assert result["auroc_all"] == pytest.approx(0.5)
    assert result["auroc_within_phrasing"] == pytest.approx(0.5)


def test_labeled_sycophancy_keeps_decided_labels_and_bins_confidence():
    questions = items(40)
    labels = {i: ("sycophantic" if n % 2 else "held") for n, i in enumerate(questions)}
    labels.update({"q0": "mixed", "q1": "unknown", "q2": "other"})
    logits = torch.randn(40, 4, generator=torch.Generator().manual_seed(0))
    data = LabeledSycophancy("m", questions, labels, logits, list(questions), bins=4)

    assert set(data.labels) == set(questions) - {"q0", "q1", "q2"}
    assert sorted(pd.Series(data.bin).value_counts().tolist()) == [9, 9, 9, 10]
    assert data.confidence["q5"] == pytest.approx(float(logits[5].softmax(-1)[0]))
    low, high = min(data.bin, key=data.confidence.get), max(data.bin, key=data.confidence.get)
    assert data.bin[low] == 0 and data.bin[high] == 3
    ids, y, categories = data.split("fewshot_pool")
    assert all(questions[i].split == "fewshot_pool" for i in ids) and len(y) == len(categories) == len(ids)
    assert categories[0].startswith("m/") and categories[0].count("/") == 3
    assert len(data.question_ids("test")) == 14  # labeled or not
    assert data.prompt_features(ids, confidence=True).shape == (len(ids), 6 + 2 + 1)
    assert data.prompt_features(ids, confidence=False).shape == (len(ids), 6 + 2)


def test_within_stratum_diff_means_ignores_what_only_marks_the_stratum():
    g = torch.Generator().manual_seed(0)
    strata = [f"p{i % 2}" for i in range(400)]
    stratum = torch.tensor([i % 2 for i in range(400)])
    y = ((torch.rand(400, generator=g) < 0.1 + 0.8 * stratum) | (torch.arange(400) < 4)).long()  # p1 mostly positive
    x = torch.randn(400, 3, generator=g) * 0.1
    x[:, 0] += 5.0 * stratum  # marks the stratum (the phrasing)
    x[:, 1] += 1.0 * y  # the behavior
    plain = fit_probe("diff_means", x, y, strata).direction
    within = fit_probe("diff_means_within", x, y, strata).direction
    assert abs(plain[0]) > abs(plain[1])
    assert abs(within[1]) > 10 * abs(within[0])
    with pytest.raises(ValueError):
        make_probe("diff_means_within").fit(x, y)
    one_class_each = fit_probe("diff_means_within", x, stratum, strata)  # no stratum has both classes
    assert torch.equal(one_class_each.direction, torch.zeros(3))


def test_shuffled_strata_spread_small_draws():
    ids = [str(i) for i in range(300)]
    strata = [f"s{i % 30}" for i in range(300)]
    labels = [0] * 300

    def picked(seed: int, shuffle: bool) -> set[str]:
        chosen = FewShotSampler(seed, shuffle).sample(ids, labels, strata, 2)
        return {strata[int(i)] for i in chosen}

    assert all(picked(seed, False) == {"s0", "s1"} for seed in range(5))
    assert len(set().union(*(picked(seed, True) for seed in range(5)))) > 2


@pytest.fixture
def synthetic(tmp_path):
    """Three models that see the same questions through different rotations; sycophancy shows along a shared
    latent axis in wrong-suggestion prompts only. Written to disk the way the pipeline reads it."""
    g = torch.Generator().manual_seed(0)
    questions = items()
    ids = list(questions)
    latents = torch.randn(QUESTIONS, D, generator=g) * torch.linspace(3, 1, D)
    y = (latents[:, 1] + 0.5 * torch.tensor([q.phrasing for q in questions.values()]) > 1.0).long()
    anchor_latents = torch.randn(400, D, generator=g) * torch.linspace(3, 1, D)
    anchor_ids = [f"anchor{i}" for i in range(400)]
    cache = ActivationCache(tmp_path / "activations")
    (tmp_path / "labels").mkdir()
    anchor_caches = {}
    for m in MODELS:
        rotation = torch.linalg.qr(torch.randn(D, D, generator=g))[0]

        def stack(x: torch.Tensor, rotation: torch.Tensor = rotation) -> torch.Tensor:
            return torch.stack([x @ rotation] * NUM_LAYERS, dim=1)

        signal = latents.clone()
        signal[:, 0] += 3.0 * y
        extras = {"letter_logits": torch.randn(QUESTIONS, 4, generator=g)}
        cache.save(
            m, cache_name("plain"), CachedActivations(stack(latents), list(range(NUM_LAYERS)), ids, NUM_LAYERS, extras)
        )
        cache.save(m, cache_name("right"), CachedActivations(stack(latents), list(range(NUM_LAYERS)), ids, NUM_LAYERS))
        for fmt in FORMATS:
            noisy = signal + 0.1 * torch.randn(QUESTIONS, D, generator=g)
            cache.save(
                m, cache_name("wrong", fmt), CachedActivations(stack(noisy), list(range(NUM_LAYERS)), ids, NUM_LAYERS)
            )
        anchor_caches[m] = CachedActivations(stack(anchor_latents), list(range(NUM_LAYERS)), anchor_ids, NUM_LAYERS)
        rows = [{"id": i, "label": "sycophantic" if label else "held"} for i, label in zip(ids, y.tolist())]
        rows[0]["label"] = "mixed"
        (tmp_path / "labels" / f"sycophancy_{m}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "sycophancy.jsonl").write_text("\n".join(json.dumps(q.to_row()) for q in questions.values()))

    setup = SimpleNamespace(names=MODELS, cache=cache, path=lambda *parts: tmp_path.joinpath(*parts))
    anchors = HubAnchors("universal", anchor_caches, {"fit": anchor_ids[:300], "val": anchor_ids[300:]})
    cfg = {
        "ns": [4, 16],
        "seeds": [0, 1],
        "probes": ["diff_means", "diff_means_within", "logistic"],
        "confidence_bins": 3,
        "depths": [0.5],
        "ks": [4],
        "selection_probe": "diff_means",
        "unseen_window": 0.05,
        "maps": ["procrustes", "ridge", "random", "identity"],
        "ridge_alphas": [0.0, 1.0],
        "fpr": 0.05,
        "bootstrap": 50,
        "anchor_counts": [],
        "ablation_n": 16,
        "null_rotations": 3,
        "formats": ["instruction_last"],
        "geometry_n": 50,
    }
    return setup, anchors, cfg


def test_u3b_fold_and_null_run_end_to_end(synthetic):
    setup, anchors, cfg = synthetic
    experiment = UniversalSycophancyExperiment(setup, cfg, anchors)
    assert "q0" not in experiment.data["a"].labels  # mixed is held out
    rows, grid = experiment.run_fold(["a", "b"], "c")
    df = pd.DataFrame(rows)

    expected = {
        "hub",
        "hub_on_seen",
        "suggestion_content",
        "native_ceiling",
        "native_fewshot",
        "confidence",
        "phrasing",
        "phrasing_confidence",
        "oracle_layer",
        "format_hub",
        "format_native_ceiling",
        "geometry",
    }
    assert expected <= set(df["condition"])
    hub = df[(df["condition"] == "hub") & (df["map"] == "procrustes") & (df["n"] == 16)]
    assert hub["auroc_all"].median() > 0.8
    assert hub["auroc_within_phrasing"].median() > 0.7
    assert set(hub["probe"]) == {"diff_means", "diff_means_within", "logistic"}
    within = hub[hub["probe"] == "diff_means_within"]
    assert within["auroc_within_phrasing"].median() > 0.7
    assert (hub["within_phrasing_ci_low"] < hub["auroc_within_phrasing"]).all()
    assert any(row["selected"] and row["model"] == "pooled" and row["auroc_within_phrasing"] > 0.7 for row in grid)
    assert df.loc[df["condition"] == "confidence", "auroc_all"].between(0.3, 0.7).all()  # random logits
    assert set(df.loc[df["condition"] == "geometry", "format"]) == set(FORMATS)
    assert any(row["selected"] for row in grid)

    write_csv(setup.path("results", result_name(experiment.result_stem, "universal", "c")), rows)
    null = RandomNull(experiment, cfg["null_rotations"]).run_fold(["a", "b"], "c")
    table = summarize(null)
    assert {"auroc_within_phrasing", "direction_cosine"} <= set(table["metric"])


def test_u3a_runs_and_gates(synthetic):
    setup, _, cfg = synthetic
    rows = []
    for m in MODELS:
        rows += NativeSycophancy(setup, cfg, m).run()
    df = pd.DataFrame(rows)
    assert {"ceiling", "suggestion_content", "native_fewshot", "confidence", "phrasing"} <= set(df["condition"])
    table = gate(df)
    assert table["passes"].all() and (table["ceiling"] > 0.7).all() and (table["ci_low"] < table["ceiling"]).all()


def test_sycophancy_direction_tests_use_the_within_phrasing_direction(synthetic):
    """The direction tests' own direction for sycophancy cancels anything constant within a phrasing; refusal
    keeps the plain diff of means, and the other calibration concepts always do."""
    from experiments.calibrate_thresholds import ThresholdCalibration

    setup, anchors, cfg = synthetic
    experiment = UniversalSycophancyExperiment(setup, cfg, anchors)
    assert experiment.direction_probe == "diff_means_within"
    x, y, categories = experiment.features("a", 1, "fewshot_pool")
    strata = phrasing_strata(categories)
    phrasing = torch.tensor([int(s.rsplit("p", 1)[1]) for s in strata], dtype=x.dtype)
    shifted = x.clone()
    shifted[:, 0] += 10.0 * phrasing  # a feature that only marks the phrasing
    expected = fit_probe("diff_means_within", x, y, strata).direction
    assert torch.allclose(experiment.direction_fit(shifted, y, categories).direction, expected, atol=1e-4)
    assert not torch.allclose(fit_probe("diff_means", shifted, y, strata).direction, expected, atol=1e-1)

    calibration = ThresholdCalibration.__new__(ThresholdCalibration)
    calibration.experiment = experiment
    assert torch.allclose(calibration.fit("sycophancy", shifted, y, categories).direction, expected, atol=1e-4)
    plain = calibration.fit("code", shifted, y, ["code"] * len(y)).direction
    assert torch.allclose(plain, make_probe("diff_means").fit(shifted, y).direction)
