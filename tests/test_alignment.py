import torch

from platos_cave.alignment.controls import IdentityMap, RandomOrthogonalMap
from platos_cave.alignment.hub import SharedSpace
from platos_cave.alignment.procrustes import PCAReducer, ProcrustesMap
from platos_cave.alignment.regression import RidgeMap


def random_rotation(d: int, seed: int) -> torch.Tensor:
    """A random d x d orthogonal matrix."""
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(seed)))
    return q


def test_procrustes_recovers_rotation_scale_and_shift():
    x = torch.randn(500, 16)
    rotation = random_rotation(16, 1)
    y = 3.0 * x @ rotation + 5.0
    fitted = ProcrustesMap().fit(x, y)
    assert torch.allclose(fitted.rotation, rotation, atol=1e-4)
    assert abs(fitted.scale - 3.0) < 1e-4
    assert torch.allclose(fitted.transform(x), y, atol=1e-3)
    assert torch.allclose(fitted.inverse(y), x, atol=1e-3)


def test_procrustes_handles_different_dimensions():
    x = torch.randn(300, 10)
    y = torch.cat([x @ random_rotation(10, 2), torch.zeros(300, 4)], dim=1)
    fitted = ProcrustesMap().fit(x, y)
    assert fitted.rotation.shape == (10, 14)
    assert torch.allclose(fitted.transform(x), y, atol=1e-3)


def test_ridge_alpha_zero_is_least_squares():
    x = torch.randn(400, 8)
    weights = torch.randn(8, 6)
    y = x @ weights + 1.0
    fitted = RidgeMap(0.0).fit(x, y)
    assert torch.allclose(fitted.transform(x), y, atol=1e-3)


def test_ridge_select_prefers_small_alpha_on_clean_data():
    x, x_val = torch.randn(400, 8), torch.randn(100, 8)
    weights = torch.randn(8, 6)
    chosen = RidgeMap.select(x, x @ weights, x_val, x_val @ weights, [0.0, 1e4])
    assert chosen.alpha == 0.0


def test_controls_do_not_recover_the_pairing():
    x = torch.randn(500, 16)
    y = x @ random_rotation(16, 3)
    for control in (RandomOrthogonalMap(seed=0), IdentityMap()):
        error = (control.fit(x, y).transform(x) - y).norm() / y.norm()
        assert error > 0.5


def test_pca_truncation_matches_refit():
    x = torch.randn(200, 30) @ torch.randn(30, 30)
    full = PCAReducer(20).fit(x)
    assert torch.allclose(full.truncated(5).transform(x).abs(), PCAReducer(5).fit(x).transform(x).abs(), atol=1e-3)


def test_shared_space_aligns_rotated_copies_and_registers_a_new_model():
    latent = torch.randn(600, 12)
    models = {f"m{i}": latent @ random_rotation(12, 10 + i) * (i + 1) for i in range(4)}
    hub = SharedSpace(k=12).fit({name: models[name] for name in ("m0", "m1", "m2")})
    hub.register("m3", models["m3"])
    consensus = hub.consensus({name: models[name] for name in ("m0", "m1", "m2")})
    assert hub.alignment_error("m3", models["m3"], consensus) < 1e-3
    # a linear readout trained in the hub on one model works on another
    readout = torch.linalg.lstsq(hub.to_hub("m0", models["m0"]), latent[:, :1]).solution
    prediction = hub.to_hub("m3", models["m3"]) @ readout
    assert torch.corrcoef(torch.cat([prediction.T, latent[:, :1].T]))[0, 1] > 0.99
