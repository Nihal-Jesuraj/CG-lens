"""Data-free tests for the v4.1 selection, bootstrap, PCG and aggregation code."""
import numpy as np
import pandas as pd

from src import cg
from src.followup_stats import (
    aggregate_quantum_runs,
    bootstrap_kstar,
    lopo_kstar,
    padded_mean_curve,
    select_interior_lambda,
    select_joint_cells,
    select_k,
)
from scripts.followup.V4_inference import analyse


def test_kstar_padded_mean_keeps_converged_values():
    # Slice 1 stops at K = 2; slice 2 reaches K = 3.  The padded mean carries
    # slice 1's converged value forward instead of dropping it at K = 3.
    curves = [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0, 5.0]]
    mean = padded_mean_curve(curves, length=4)
    assert np.allclose(mean, [1.5, 2.5, 3.5, 4.0])
    assert select_k(mean) == 3

    # A late value is not estimated on a shrinking easy subset: the converged
    # 3.0 stays in the average at K = 3.
    assert mean[3] == 0.5 * (3.0 + 5.0)


def test_kstar_bootstrap_and_lopo_are_in_range():
    rng = np.random.default_rng(0)
    groups = np.repeat([f"p{i}" for i in range(5)], 2)
    matrix = rng.normal(size=(10, 4))
    matrix[:, 2] += 1.0  # peak at K = 2
    boot = bootstrap_kstar(matrix, groups, B=200, seed=0)
    assert boot["n_patients"] == 5
    assert boot["full_K"] == 2
    assert boot["boot_K"].shape == (200,)
    assert boot["boot_K"].min() >= 0 and boot["boot_K"].max() < 4
    assert 0.0 <= boot["boot_share_full"] <= 1.0
    assert boot["boot_K_p025"] <= boot["boot_K_p975"]

    lopo = lopo_kstar(matrix, groups)
    assert len(lopo) == 5
    assert all(0 <= r["K"] < 4 for r in lopo)
    assert all(r["regret"] >= 0 for r in lopo)


def test_joint_cell_tie_breaks_toward_smaller_k():
    cells = [
        dict(lam=0.01, mu=0.1, K=2, val_psnr=30.0),
        dict(lam=0.01, mu=0.1, K=5, val_psnr=30.0),
        dict(lam=0.001, mu=0.01, K=2, val_psnr=29.9),
    ]
    best = select_joint_cells(cells)
    assert best["K"] == 2 and best["mu"] == 0.1


def test_pcg_baseline_reaches_tolerance_faster_than_cg():
    A = np.diag([1.0, 10.0, 100.0, 1000.0])
    A += 0.1 * np.ones((4, 4))
    b = np.array([1.0, -2.0, 3.0, 0.5])
    xp, itp, conv = cg.jacobi_pcg(lambda v: A @ v, b, np.diag(A), rtol=1e-10, maxit=100)
    xc = cg.cg(lambda v: A @ v, b, rtol=1e-10, maxit=100)
    assert conv
    assert np.linalg.norm(A @ xp - b) <= 1e-8 * np.linalg.norm(b)
    assert itp <= xc.iters


def test_quantum_diagnostics_aggregate_shape_and_means():
    rows = []
    for fold in (0, 1):
        for level in ("original", "M0_R4_SNR25", "M1_R4_SNR25", "M2_R4_SNR25"):
            rows.append(
                dict(
                    level=level,
                    fold=fold,
                    repeat=0,
                    quantum_stable_rank=1.0 + fold,
                    rbf_stable_rank=2.0 + fold,
                    quantum_kta=0.01 + 0.001 * fold,
                    rbf_kta=0.02 + 0.001 * fold,
                    geometric_difference=100.0 + fold,
                )
            )
    agg = aggregate_quantum_runs(pd.DataFrame(rows))
    assert len(agg) == 4
    original = next(r for r in agg if r["level"] == "original")
    assert original["n"] == 2 and original["n_folds"] == 2
    assert np.isclose(original["quantum_stable_rank_mean"], 1.5)
    assert np.isclose(original["rbf_kta_mean"], 0.0205)


def test_clustered_inference_constant_shift_and_null():
    pids = [f"p{i}" for i in range(10)]
    rows = []
    for j, pid in enumerate(pids):
        for k in range(2):
            sid = 2 * j + k
            shift = 0.5 if j % 2 == 0 else -0.5
            rows.append(dict(slice_index=sid, pid=pid, R=4, metric="psnr", method="M2*", value=30.0 + shift))
            rows.append(dict(slice_index=sid, pid=pid, R=4, metric="psnr", method="ADMM", value=30.0))
    out = analyse(pd.DataFrame(rows), a_label="M2*")
    row = out[out.B == "ADMM"].iloc[0]
    assert np.isclose(row.mean_diff, 0.0)
    assert not row.significant

    rows = []
    for j, pid in enumerate(pids):
        for k in range(2):
            sid = 2 * j + k
            rows.append(dict(slice_index=sid, pid=pid, R=4, metric="psnr", method="M2*", value=30.5))
            rows.append(dict(slice_index=sid, pid=pid, R=4, metric="psnr", method="ADMM", value=30.0))
    out = analyse(pd.DataFrame(rows), a_label="M2*")
    row = out[out.B == "ADMM"].iloc[0]
    assert np.isclose(row.mean_diff, 0.5)
    assert row.ci_lo > 0 and row.ci_hi > 0
    assert row.significant


def test_highR_lambda_selection_flags_interior_and_edge():
    lams = [1e-4, 1e-3, 1e-2, 1e-1]
    rows = []
    for solver, peak in (("ADMM", 1e-3), ("PDHG", 1e-4)):
        for lam in lams:
            rows.append(dict(R=12, solver=solver, lam=lam, psnr=25.0 - abs(np.log10(lam / peak))))
    out = select_interior_lambda(pd.DataFrame(rows), ["R", "solver"])
    by = {r["solver"]: r for r in out}
    assert by["ADMM"]["lam"] == 1e-3 and not by["ADMM"]["at_edge"]
    assert by["PDHG"]["lam"] == 1e-4 and by["PDHG"]["at_edge"]
    assert by["ADMM"]["min_neighbour_gap_db"] > 0
