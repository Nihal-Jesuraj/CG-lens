import numpy as np

from src import mri_ops as mo
from src import wavelet as wv


def test_wavelet_roundtrip():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((32, 32))
    c = wv.wt(x)
    xr = wv.iwt(c)
    assert xr.shape == x.shape
    assert np.allclose(x, xr, atol=1e-10)


def test_wavelet_fista_full_mask_lam_zero_recovers():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((32, 32))
    M = np.ones_like(x)
    y = mo.A(x, M)
    xh, info = wv.fista(y, M, 0.0, outer=300, rtol=1e-10)
    assert info["iters"] > 0
    assert np.linalg.norm(xh - x) / np.linalg.norm(x) < 1e-6


def test_wavelet_fista_objective_decreases():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((32, 32))
    M = mo.make_mask(32, 4, (4, 7))
    y = mo.A(x, M)
    xh, info = wv.fista(y, M, 1e-3, outer=80)
    hist = info["objective"]
    assert hist[-1] <= hist[0]
    assert np.isfinite(xh).all()


def test_lipschitz_projection_bound():
    M = mo.make_mask(32, 4, (4, 11))
    L = wv.lipschitz_power(M)
    assert 0.0 < L <= 1.0 + 1e-8
