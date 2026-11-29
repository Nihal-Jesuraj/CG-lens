"""Tests for the E10 gate-level QFT (T10.1--T10.5).

The reference is the explicit DFT matrix for small ``n`` and numpy's orthonormal
``fft2`` for the two-axis 128x128 transform.  Tolerances are absolute on the
statevector entries; the gate decomposition is exact in real arithmetic, so the
observed errors are at the 1e-14 level.
"""
import numpy as np
import pytest

from src.quantum.qft import (
    apply_qft,
    postselection_probability,
    qft2,
    qft2_gate_count,
    qft_gate_count,
    qft_matrix,
)

TOL = 1e-10


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_qft_matches_the_explicit_dft_matrix(n):
    out = apply_qft(np.eye(2 ** n, dtype=np.complex128), n)
    assert np.abs(out - qft_matrix(n)).max() < TOL


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_qft_is_unitary_and_inverse_round_trips(n):
    rng = np.random.default_rng(n)
    psi = rng.normal(size=(3, 2 ** n)) + 1j * rng.normal(size=(3, 2 ** n))
    psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    out = apply_qft(psi, n)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=TOL)
    assert np.abs(apply_qft(out, n, inverse=True) - psi).max() < TOL


def test_two_axis_qft_matches_numpy_fft2():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 8, 8))
    assert np.abs(qft2(x, inverse=True) - np.fft.fft2(x, norm="ortho")).max() < TOL
    assert np.abs(qft2(qft2(x, inverse=True), inverse=False) - x).max() < TOL


def test_gate_counts_are_the_textbook_decomposition():
    assert qft_gate_count(7) == 7 + 21 + 3
    assert qft2_gate_count(128) == 62
    with pytest.raises(ValueError):
        qft2_gate_count(100)


def test_postselection_probability_matches_the_sampled_fraction():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(128, 128))
    full = np.ones((128, 128))
    assert abs(postselection_probability(x, full) - 1.0) < TOL
    mask = (rng.random((128, 128)) < 0.25).astype(float)
    k = np.fft.fft2(x, norm="ortho")
    manual = np.sum(np.abs(mask * k) ** 2) / np.sum(np.abs(k) ** 2)
    assert abs(postselection_probability(x, mask) - manual) < 1e-12
    assert 0.0 <= postselection_probability(x, mask) <= 1.0
