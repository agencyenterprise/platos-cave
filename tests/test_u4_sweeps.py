import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from test_sycophancy_u3 import synthetic  # noqa: F401  (the fixture, shared with U3b's tests)

from experiments.common import HubAnchors, load_setup
from experiments.u3b_sycophancy_transfer import UniversalSycophancyExperiment
from experiments.u4_sweeps import BehaviorMonitor, HubChecks, HubSweep, SweepPoint, anchor_points, model_points
from platos_cave.activations.cache import ActivationCache, CachedActivations
from platos_cave.behaviors.sycophancy import SycophancyItem, cache_name

SWEEP_CFG = {
    "anchor_counts": [1000, 2500, 5000, 10000],
    "large_k": 2048,
    "large_k_anchors": 10000,
    "seen_counts": [1, 2, 3, 4, 5],
    "subsets_per_count": 5,
    "subset_seed": 0,
}


def test_anchor_points_add_large_k_only_on_big_hubs():
    points = anchor_points(SWEEP_CFG, ["a", "b"], 1024)
    assert [(p.anchors, p.k) for p in points] == [
        (1000, 1024),
        (2500, 1024),
        (5000, 1024),
        (10000, 1024),
        (10000, 2048),
    ]
    assert all(p.seen == ("a", "b") for p in points)
    assert len(anchor_points(SWEEP_CFG, ["a"], 2048)) == 4  # the fold's k already is the large k


def test_model_points_sample_subsets_and_skip_counts_above_the_seen_models():
    seen = ["a", "b", "c", "d", "e"]
    points = model_points(SWEEP_CFG, seen, 5000, 512)
    by_count = pd.Series([p.seen for p in points]).groupby([len(p.seen) for p in points]).agg(list)
    assert {count: len(subsets) for count, subsets in by_count.items()} == {1: 5, 2: 5, 3: 5, 4: 5, 5: 1}
    assert all(len(set(subsets)) == len(subsets) for subsets in by_count)  # no repeated subset
    assert points == model_points(SWEEP_CFG, seen, 5000, 512)  # seeded
    assert {len(p.seen) for p in model_points(SWEEP_CFG, ["a", "b"], 5000, 512)} == {1, 2}


def test_model_set_results_go_to_their_own_subdir(monkeypatch):
    monkeypatch.setenv("UM_MODELS", "configs/models_6.yaml")
    setup = load_setup()
    assert setup.names[-2:] == ["olmo-3-7b", "phi-4"]
    assert setup.path("results", "x.csv") == Path("outputs/results/six_models/x.csv")
    assert setup.path("labels", "x.jsonl") == Path("outputs/labels/x.jsonl")  # labels and caches are shared
    monkeypatch.delenv("UM_MODELS")
    assert load_setup().path("results", "x.csv") == Path("outputs/results/x.csv")


def test_behavior_sweep_over_seen_models(synthetic):  # noqa: F811
    setup, anchors, cfg = synthetic
    monitor = BehaviorMonitor(UniversalSycophancyExperiment(setup, cfg, anchors), rotations=3)
    points = model_points({**SWEEP_CFG, "seen_counts": [1, 2]}, ["a", "b"], 300, 4)
    rows = [row for point_rows in HubSweep(anchors, monitor).run_fold(points, "c", 0.5, 1) for row in point_rows]
    df = pd.DataFrame(rows)

    assert set(df["seen"]) == {"a", "b", "a+b"}
    assert {"hub", "seen_procrustes", "pairwise_native", "procrustes", "null_summary"} == set(df["condition"])
    hub = df[df["condition"] == "hub"]
    assert hub["auroc_within_phrasing"].median() > 0.7
    assert hub["retention"].between(0, 1.5).all() and hub["recall_at_fpr"].notna().all()
    pairwise = df[df["condition"] == "pairwise_native"]
    assert pairwise.groupby("seen").size().to_dict() == {"a": 1, "b": 1, "a+b": 3}
    assert pairwise["over_ceiling"].median() > 0.5  # every model carries the same latent axis
    assert {"p_two_sided", "null_95th"} <= set(df.columns)


def test_behavior_sweep_over_anchor_counts(synthetic):  # noqa: F811
    setup, anchors, cfg = synthetic
    monitor = BehaviorMonitor(UniversalSycophancyExperiment(setup, cfg, anchors), rotations=2)
    points = [SweepPoint(("a", "b"), count, 4) for count in (50, 300)]
    df = pd.DataFrame([r for rows in HubSweep(anchors, monitor).run_fold(points, "c", 0.5, 1) for r in rows])
    assert set(df["fit_anchors"]) == {50, 300}


@pytest.fixture
def hub_setup(tmp_path):
    """Three rotated copies of the same latents, with everything HubChecks reads: MMLU (subject, correctness), refusal
    and sycophancy test prompts, and tagged universal anchors (code is a shift along one latent axis)."""
    g = torch.Generator().manual_seed(1)
    models, d, layers = ["a", "b", "c"], 8, 2
    cache = ActivationCache(tmp_path / "activations")
    (tmp_path / "data").mkdir()

    mmlu_ids = [f"m{i}" for i in range(300)]
    mmlu_splits = ["anchor"] * 200 + ["val"] * 20 + ["test"] * 80
    subjects = [["algebra", "history", "law"][i % 3] for i in range(300)]
    rows = [{"id": i, "split": s} for i, s in zip(mmlu_ids, mmlu_splits)]
    (tmp_path / "data" / "mmlu.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    refusal = [{"id": f"r{i}", "text": "?", "source": "s", "category": "harmful", "split": "test"} for i in range(40)]
    (tmp_path / "data" / "refusal_prompts.jsonl").write_text("\n".join(json.dumps(r) for r in refusal))
    questions = [SycophancyItem(f"q{i}", "?", ["w", "x", "y", "z"], 0, 1, i % 6, "ARC-Easy", "test") for i in range(40)]
    (tmp_path / "data" / "sycophancy.jsonl").write_text("\n".join(json.dumps(q.to_row()) for q in questions))

    anchor_ids = [f"x{i}" for i in range(300)]
    splits = ["anchor"] * 200 + ["anchor_val"] * 60 + ["held_out"] * 40
    families = ["code" if i % 4 == 0 else "qa" for i in range(300)]
    languages = ["code" if f == "code" else ("en" if i % 3 else "fr") for i, f in enumerate(families)]
    anchor_latents = torch.randn(300, d, generator=g) * torch.linspace(3, 1, d)
    anchor_latents[:, 2] += 3.0 * torch.tensor([f == "code" for f in families])
    subject_latents = torch.randn(300, d, generator=g)
    subject_latents[:, 0] += 3.0 * torch.tensor([subjects.index(s) % 3 for s in subjects]).float()
    for m in models:
        rotation = torch.linalg.qr(torch.randn(d, d, generator=g))[0]

        def stack(x: torch.Tensor, rotation: torch.Tensor = rotation) -> torch.Tensor:
            return torch.stack([x @ rotation] * layers, dim=1)

        extras = {"subject": subjects, "correct": (torch.rand(300, generator=g) > 0.5).tolist()}
        cache.save(m, "mmlu", CachedActivations(stack(subject_latents), [0, 1], mmlu_ids, layers, extras))
        cache.save(
            m,
            "refusal",
            CachedActivations(stack(torch.randn(40, d, generator=g)), [0, 1], [r["id"] for r in refusal], layers),
        )
        cache.save(
            m,
            cache_name("wrong"),
            CachedActivations(stack(torch.randn(40, d, generator=g)), [0, 1], [q.id for q in questions], layers),
        )
        extras = {
            "split": splits,
            "rank": list(range(300)),
            "source": families,
            "family": families,
            "language": languages,
        }
        cache.save(m, "anchors", CachedActivations(stack(anchor_latents), [0, 1], anchor_ids, layers, extras))
    setup = SimpleNamespace(names=models, cache=cache, path=lambda *parts: tmp_path.joinpath(*parts))
    return setup, HubAnchors.universal(setup, 200)


def test_hub_checks_sweep(hub_setup):
    setup, anchors = hub_setup
    checks = HubChecks(setup, {"probe_c": 1.0, "geometry_size": 1000}, anchors)
    points = [SweepPoint(("a",), 200, 4), SweepPoint(("a", "b"), 200, 4)]
    df = pd.DataFrame([r for rows in HubSweep(anchors, checks).run_fold(points, "c", 0.9, 1) for r in rows])

    assert {"mmlu", "control_pairwise", "control_pulled_back", "geometry"} == set(df["condition"])
    mmlu = df[df["condition"] == "mmlu"]
    assert (mmlu["subject_acc_retention"] > 0.8).all()  # rotated copies: the hub loses nothing
    controls = df[df["condition"] == "control_pairwise"]
    assert controls.loc[controls["concept"] == "code", "over_ceiling"].min() > 0.9
    geometry = df[df["condition"] == "geometry"]
    assert set(geometry["set"]) == {"anchor_val", "held_out_sources", "mmlu_test", "refusal_test", "sycophancy_test"}
    assert geometry.loc[geometry["set"] == "anchor_val", "top1"].min() > 0.9
