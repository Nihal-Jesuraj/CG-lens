"""Unit tests for the E9 runner's pure helpers (no experiment is run)."""
import math

import numpy as np
from scipy import stats as sps

from experiments.e9_qsvm import (
    _argbest,
    _edge_value,
    _mde,
    _means,
    _shot_noise_cross,
    amended_s_grid,
    level_spec,
    run_protocol_b,
)


def test_level_spec_round_trip():
    assert level_spec("original") == ("original", None, None)
    assert level_spec("M1_R4_SNR25") == ("M1", 4, 25.0)
    assert level_spec("M2_R4_SNRinf") == ("M2", 4, math.inf)


def test_shot_noise_cross_shape_range_and_convergence():
    rng = np.random.default_rng(0)
    K = np.array([[0.5, 0.25], [0.75, 1.0]])
    Khat = _shot_noise_cross(K, 100000, rng)
    assert Khat.shape == K.shape
    assert Khat.min() >= 0.0 and Khat.max() <= 1.0
    assert np.allclose(Khat, K, atol=0.01)


def test_edge_value_low_high_and_interior():
    assert _edge_value([0.1, 1.0, 10.0, 100.0], 0.1, 10.0) == (0.01, "low")
    assert _edge_value([0.1, 1.0, 10.0, 100.0], 100.0, 10.0) == (1000.0, "high")
    assert _edge_value([0.1, 1.0, 10.0, 100.0], 1.0, 10.0) == (None, None)


def test_argbest_uses_first_in_declared_grid_order():
    means = {(0.1, 0.25): 0.5, (0.1, 0.5): 0.5, (1.0, 0.25): 0.5}
    best, val = _argbest(means, [0.1, 1.0], [0.25, 0.5])
    assert best == (0.1, 0.25)
    assert val == 0.5


def test_means_ignores_non_finite_folds():
    means = _means({(0.1, 0.25): [0.5, np.nan, 0.7]}, [0.1], [0.25])
    assert abs(means[(0.1, 0.25)] - 0.6) <= 1e-12


def test_mde_matches_the_declared_formula():
    d = np.array([0.01, -0.02, 0.03, 0.00, 0.01, -0.01, 0.02, 0.04, -0.03, 0.00, 0.01, 0.02, -0.01, 0.03, 0.00])
    n_train, n_test = 233.0, 61.0
    J = len(d)
    s_d = float(np.std(d, ddof=1))
    factor = 1.0 / J + n_test / n_train
    for alpha in (0.05, 0.0125):
        manual = (sps.t.ppf(1.0 - alpha / 2.0, J - 1) + sps.t.ppf(0.80, J - 1)) * math.sqrt(factor * s_d ** 2)
        assert abs(_mde(d, n_train, n_test, alpha) - manual) <= 1e-12


def test_amended_s_grid_reads_the_a1_change():
    amendment = {"changes": [{"id": "A2"}, {"id": "A1", "to": [0.0125, 0.025, 0.05, 0.1]}]}
    assert amended_s_grid(amendment) == [0.0125, 0.025, 0.05, 0.1]


def test_amended_s_grid_rejects_missing_or_unsorted_grid():
    for amendment in (
        {"changes": [{"id": "A2"}]},
        {"changes": [{"id": "A1", "to": [0.1, 0.05, 0.025, 0.0125]}]},
        {"changes": [{"id": "A1", "to": [0.05, 0.05, 0.1, 0.2]}]},
    ):
        try:
            amended_s_grid(amendment)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"expected SystemExit for {amendment}")


def test_protocol_b_tuning_rows_override_the_primary_run_id():
    rng = np.random.default_rng(0)
    n = 30
    X = rng.normal(size=(n, 16))
    y = np.array([1, -1] * (n // 2))
    pids = np.array([f"p{i // 2}" for i in range(n)])
    fold = {"repeat": 0, "fold": 0, "train": list(range(20)), "test": list(range(20, 30)),
            "inner": [(np.arange(14), np.arange(14, 20))]}
    params = {("original", 0, 0, "qsvm"): {"C": 1.0, "s": 0.05, "g": np.nan},
              ("original", 0, 0, "rbf"): {"C": 1.0, "s": np.nan, "g": 1.0}}
    rows, tuning, oof = run_protocol_b(["original"], {"original": X}, y, pids, np.arange(n),
                                       [fold], 8, 2, "zz", params)
    assert rows and tuning and oof
    assert {r["run_id"] for r in tuning} == {"X7"}
    assert {r["protocol"] for r in tuning} == {"B"}
