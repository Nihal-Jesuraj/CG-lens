"""Wavelet-l1 FISTA baseline for the v3 reconstruction comparison.

The transform is an orthonormal db4 wavelet decomposition (three levels,
periodic boundary).  The objective is

    0.5 * ||A x - y||_2^2 + lam * ||W x||_1,

where ``A`` is the single-coil MRI forward operator and ``W`` is the wavelet
transform.  FISTA uses a power-iteration estimate of the Lipschitz constant of
``A^H A``; the step is ``1 / L``.  All wavelet coefficients, including the
coarsest approximation, are soft-thresholded (the convention used by the D7
self-test implementation).

This module is a baseline, not a claim of a new method.  It is deliberately
small and testable: the transform round-trip and the ``lam = 0`` full-mask
recovery are covered by ``tests/test_v3_recon.py``.
"""
from __future__ import annotations

import numpy as np
import pywt

from src import mri_ops as mo

WAVELET = "db4"
LEVEL = 3
MODE = "periodization"


def wt(x: np.ndarray):
    return pywt.wavedec2(x, WAVELET, level=LEVEL, mode=MODE)


def iwt(coeffs):
    return pywt.waverec2(coeffs, WAVELET, mode=MODE)


def _soft(v: np.ndarray, t: float) -> np.ndarray:
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def soft_coeffs(coeffs, t: float):
    """Soft-threshold every coefficient array, including the approximation."""
    out = [_soft(coeffs[0], t)]
    for detail in coeffs[1:]:
        out.append(tuple(_soft(a, t) for a in detail))
    return out


def wavelet_norm(x: np.ndarray) -> float:
    c = wt(x)
    total = float(np.sum(np.abs(c[0])))
    total += sum(float(np.sum(np.abs(a))) for d in c[1:] for a in d)
    return total


def objective(x: np.ndarray, y: np.ndarray, M: np.ndarray, lam: float) -> float:
    r = mo.A(x, M) - y
    return 0.5 * float(np.sum(np.abs(r) ** 2)) + lam * wavelet_norm(x)


def lipschitz_power(M: np.ndarray, n_iter: int = 40, seed: int = 2026) -> float:
    """Estimate ||A^H A||_2 by power iteration (A^H A is a projection)."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(M.shape)
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(n_iter):
        w = mo.AHA(v, M)
        nw = np.linalg.norm(w)
        if nw == 0:
            return 1.0
        lam = float(np.vdot(v, w).real)
        v = w / nw
    return max(lam, 1e-12)


def fista(
    y: np.ndarray,
    M: np.ndarray,
    lam: float,
    outer: int = 400,
    rtol: float = 1e-6,
    step: float | None = None,
    store_objective: bool = True,
):
    """FISTA for wavelet-l1 MRI reconstruction.

    Returns ``(x, info)`` with ``info["iters"]``, ``info["matvecs"]``,
    ``info["converged"]`` and, optionally, ``info["objective"]``.
    """
    b = mo.AH(y, M)
    if step is None:
        step = 1.0 / lipschitz_power(M)
    x = b.copy()
    xold = x.copy()
    t = 1.0
    hist = [objective(x, y, M, lam)] if store_objective else []
    converged = False
    iters = 0
    for k in range(outer):
        grad = mo.AHA(xold, M) - b
        v = xold - step * grad
        x_new = iwt(soft_coeffs(wt(v), lam * step))
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        xold = x_new + ((t - 1.0) / t_new) * (x_new - x)
        rel = np.linalg.norm(x_new - x) / max(np.linalg.norm(x), 1e-300)
        x = x_new
        t = t_new
        iters = k + 1
        if store_objective:
            hist.append(objective(x, y, M, lam))
        if rel < rtol:
            converged = True
            break
    info = dict(
        method="WAVELET",
        lam=float(lam),
        wavelet=WAVELET,
        level=LEVEL,
        step=float(step),
        iters=int(iters),
        matvecs=int(2 * iters),
        converged=bool(converged),
    )
    if store_objective:
        info["objective"] = hist
    return x, info
