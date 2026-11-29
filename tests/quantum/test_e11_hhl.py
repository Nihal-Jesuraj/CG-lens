"""Tests for the E11 toy (T11.1--T11.4): HHL on 4x4 systems and the cost table."""
import numpy as np
import pytest

from src.quantum.hhl import hhl_solve, ry


def _exact_spectrum_system(seed=2026):
    rng = np.random.default_rng(seed)
    lam = np.array([0.25, 0.4375, 0.625, 0.8125])   # multiples of 1/16
    Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    return Q @ np.diag(lam) @ Q.T, rng.normal(size=4)


def _generic_system():
    L = np.array([[1.0, -1.0, 0.0, 0.0], [-1.0, 2.0, -1.0, 0.0],
                  [0.0, -1.0, 2.0, -1.0], [0.0, 0.0, -1.0, 1.0]])
    A = L + 0.5 * np.eye(4)
    return A / (np.linalg.eigvalsh(A).max() + 0.2), np.array([0.3, -0.7, 0.5, 0.2])


def test_ry_is_a_rotation():
    theta = 0.7
    R = ry(theta)
    assert np.allclose(R @ R.T, np.eye(2), atol=1e-12)
    assert abs(abs(np.linalg.det(R)) - 1.0) < 1e-12


def test_exact_spectrum_case_inverts_exactly():
    A, b = _exact_spectrum_system()
    r = hhl_solve(A, b, n_clock=4)
    assert r["fidelity_vs_exact"] > 1.0 - 1e-9
    assert 0.0 < r["success_probability"] <= 1.0
    assert r["n_qubits"] == 7


def test_clock_resolution_error_shrinks():
    A, b = _generic_system()
    fids = [hhl_solve(A, b, n_clock=n)["fidelity_vs_exact"] for n in (5, 6, 9)]
    assert fids[0] < fids[1] < fids[2]
    assert fids[-1] > 0.9999


def test_rejects_out_of_range_eigenvalues():
    with pytest.raises(ValueError):
        hhl_solve(np.diag([0.0, 0.5, 0.5, 0.5]), np.ones(4), n_clock=4)
    with pytest.raises(ValueError):
        hhl_solve(np.diag([1.0, 1.0, 1.0, 1.0]), np.ones(4), n_clock=4)


def test_cost_table_matches_the_committed_condition_numbers():
    from experiments.e11_hhl import cost_table, cg_rows

    table = cost_table(cg_rows(), eps=1e-6)
    k32 = table[table.operator == "32x32"].kappa.to_numpy()
    assert np.allclose(k32, [17.944723516625807, 44.66241719072539,
                             404.54671676037117, 4019.4952175265357])
    row = table[table.operator == "128x128"].iloc[0]
    assert abs(row.kappa - 32.49044500239292) < 1e-9
    assert row.cg_iters == 52
    assert (table.hhl_over_cg > 1.0).all()
