import pandas as pd
import torch
from test_sycophancy_u3 import synthetic  # noqa: F401  (the fixture, shared with U3b's tests)

from experiments.u3b_sycophancy_transfer import UniversalSycophancyExperiment
from experiments.unseen_layer_curve import UnseenLayerCurve, choices


def test_full_range_rules_find_the_layer_the_depth_window_misses(synthetic):  # noqa: F811
    """The unseen model carries the seen models' content only at its last layer (depth 1.0); its other layers are
    noise. The hub sits at depth 0.5, so the depth window holds only layer 1, like Qwen's late sycophancy."""
    setup, anchors, cfg = synthetic
    exp = UniversalSycophancyExperiment(setup, cfg, anchors)
    g = torch.Generator().manual_seed(2)
    for cache in (exp.states["c"], anchors.caches["c"]):
        cache.states[:, :3] = torch.randn(cache.states[:, :3].shape, generator=g) * cache.states.std()

    rows = UnseenLayerCurve(exp).run_fold(["a", "b"], "c", 0.5, 4, headline_layer=1)
    df = pd.DataFrame(rows)
    assert set(df["layer"]) == {0, 1, 2, 3}
    per_layer = df.drop_duplicates("layer").set_index("layer")
    assert per_layer["in_window"].to_dict() == {0: False, 1: True, 2: False, 3: False}
    assert per_layer["prompts"].iloc[0] > 0

    picked = choices(rows, exp.primary).set_index(["probe", "rule"])
    for kind in cfg["probes"]:
        assert picked.loc[(kind, "headline"), "layer"] == 1
        assert picked.loc[(kind, "prompt_error_window"), "layer"] == 1  # the window has nowhere else to go
        for rule in ("anchor_error_all", "prompt_error_all", "oracle"):
            assert picked.loc[(kind, rule), "layer"] == 3
        test = picked.loc[kind, "test_auroc_within_phrasing"]
        assert test["prompt_error_all"] > 0.7 > test["headline"]
