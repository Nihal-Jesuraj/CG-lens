"""V3/V4 HHL cost model with preparation, readout, PCG and precision sweeps.

POST HOC / EXPLORATORY.  This extends ``results/E11_cost.csv`` without changing
E11 or the ``paper-v2`` artefacts, and adds the V4 review items:

* a Jacobi-preconditioned CG baseline measured on the same 32x32 operators, so
  the classical side is not only the unpreconditioned hand-written solver;
* an explicit precision sweep ``eps in {1e-3, 1e-6, 1e-9}`` and a conditioning
  sweep ``kappa -> {0.1, 1, 10} * kappa``.  The latter scales the measured CG
  iteration count by ``sqrt(kappa)`` and the HHL depth by ``kappa^2``;
* the measured wavelet-FISTA matvecs from ``V3_wavelet.csv`` remain the TV
  iterative reference, but they solve a different (nonlinear) problem and are
  reported separately.

The model is

    T_circuit  = kappa^2 log2(N) / eps
    T_total    = T_circuit + c_prep * N^2 + c_read * N
    T_total_vt = kappa log2(N) / eps + c_prep * N^2 + c_read * N

against the CG work proxy ``iters * N * log2(N)``.  Constants are arbitrary
gate-count units; the model says nothing about wall-clock time and no quantum
advantage is claimed.

Outputs
-------
``results/followup/V3_hhl_cost.csv``          prefactor grid, eps = 1e-6
``results/followup/V3_hhl_pcg.csv``           measured CG vs Jacobi-PCG
``results/followup/V3_hhl_sensitivity.csv``   eps x kappa sweep
``results/followup/V3_hhl_summary.json``      combined summary
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import common, data
from src import mri_ops as mo
from src import qp_reference as qr

OUT = config.RESULTS_DIR / "followup"
PREFS = [0.1, 1.0, 10.0]
EPS_GRID = [1e-3, 1e-6, 1e-9]
KAPPA_FACTORS = [0.1, 1.0, 10.0]
E2_LAMBDA_32 = 1e-2


def jacobi_pcg(matvec, b: np.ndarray, diag: np.ndarray, rtol: float = 1e-6, maxit: int = 5000):
    """Jacobi-preconditioned CG; returns (x, iters, converged).  Baseline only."""
    x = np.zeros_like(b)
    r = b.copy()
    bn = float(np.linalg.norm(b))
    z = r / diag
    p = z.copy()
    rz = float(np.dot(r, z))
    for k in range(1, maxit + 1):
        Ap = matvec(p)
        alpha = rz / float(np.dot(p, Ap))
        x += alpha * p
        r -= alpha * Ap
        if np.linalg.norm(r) <= rtol * bn:
            return x, k, True
        z = r / diag
        rz_new = float(np.dot(r, z))
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, maxit, False


def pcg_table() -> pd.DataFrame:
    """Re-measure CG and Jacobi-PCG on the four 32x32 study operators."""
    df, img, _msk, splits = common.load_all()
    idx = splits["recon_val"]["slice_index"][0]
    x = data.area_resize(img[idx], (32, 32))
    M, y = mo.simulate(x, config.R_PRIMARY, config.SNR_PRIMARY, idx)
    b = mo.AH(y, M).ravel()
    Dm = mo.D_sparse(32)
    H0 = qr.dense_H(M)
    d = mo.D(x)

    rows = []
    from src import cg as cgm

    for mu in (1e-1, 1e-2, 1e-3, 1e-4):
        w = 1.0 / np.sqrt(d * d + mu * mu)
        H = H0 + E2_LAMBDA_32 * (Dm.T @ Dm.multiply(w[:, None])).toarray()
        ev = np.linalg.eigvalsh((H + H.T) / 2)
        kappa = float(ev[-1] / ev[0])
        r6 = cgm.cg(lambda v: H @ v, b, rtol=1e-6, maxit=2000)
        r12 = cgm.cg(lambda v: H @ v, b, rtol=1e-12, maxit=4000)
        xp, itp, conv = jacobi_pcg(lambda v: H @ v, b, np.diag(H), rtol=1e-6)
        rel = float(np.linalg.norm(H @ xp - b) / np.linalg.norm(b))
        rows.append(
            dict(
                operator="32x32",
                N=1024,
                mu=float(mu),
                kappa=kappa,
                cg_iters=int(r12.iters),
                cg_iters_1e6=int(r6.iters),
                cg_converged=bool(r12.converged),
                pcg_iters=int(itp),
                pcg_converged=bool(conv),
                pcg_relative_residual=rel,
            )
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eps", type=float, default=1e-6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    src = pd.read_csv(config.RESULTS_DIR / "E11_cost.csv")

    # ---- measured Jacobi-PCG baseline -------------------------------------
    pcg = pcg_table()
    pcg.to_csv(OUT / "V3_hhl_pcg.csv", index=False)
    pcg_by_mu = {round(float(r.mu), 6): r for _, r in pcg.iterrows()}

    # ---- prefactor grid (unchanged v3 table, with PCG columns) ------------
    rows = []
    for _, r in src.iterrows():
        N, kappa, iters = int(r["N"]), float(r["kappa"]), int(r["cg_iters"])
        log2N = float(np.log2(N))
        depth = kappa ** 2 * log2N / a.eps
        depth_vt = kappa * log2N / a.eps
        cg = iters * N * log2N
        pm = pcg_by_mu.get(round(float(r.get("mu", np.nan)), 6)) if np.isfinite(r.get("mu", np.nan)) else None
        for cp in PREFS:
            for cr in PREFS:
                total = depth + cp * N * N + cr * N
                total_vt = depth_vt + cp * N * N + cr * N
                rows.append(
                    dict(
                        operator=r["operator"],
                        N=N,
                        kappa=kappa,
                        cg_iters=iters,
                        pcg_iters=int(pm.pcg_iters) if pm is not None else np.nan,
                        eps=a.eps,
                        c_prep=cp,
                        c_read=cr,
                        cg_work_proxy=cg,
                        pcg_work_proxy=float(pm.pcg_iters * N * log2N) if pm is not None else np.nan,
                        hhl_depth_proxy=depth,
                        hhl_variable_time_proxy=depth_vt,
                        state_prep_proxy=cp * N * N,
                        readout_proxy=cr * N,
                        hhl_total_proxy=total,
                        hhl_total_vt_proxy=total_vt,
                        hhl_total_over_cg=total / cg,
                        hhl_total_vt_over_cg=total_vt / cg,
                        hhl_total_over_pcg=total / (pm.pcg_iters * N * log2N) if pm is not None else np.nan,
                        hhl_total_over_cg_1e6=total / (pm.cg_iters_1e6 * N * log2N) if pm is not None else np.nan,
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "V3_hhl_cost.csv", index=False)

    # ---- precision x conditioning sweep ----------------------------------
    eps_rows = []
    for _, r in src.iterrows():
        N, kappa, iters = int(r["N"]), float(r["kappa"]), int(r["cg_iters"])
        log2N = float(np.log2(N))
        pm = pcg_by_mu.get(round(float(r.get("mu", np.nan)), 6)) if np.isfinite(r.get("mu", np.nan)) else None
        for eps in EPS_GRID:
            for kf in KAPPA_FACTORS:
                k2 = kappa * kf
                cg_it = max(1, int(np.ceil(iters * np.sqrt(kf))))
                pcg_it = max(1, int(np.ceil(pm.pcg_iters * np.sqrt(kf)))) if pm is not None else np.nan
                total = k2 ** 2 * log2N / eps + N * N + N
                total_vt = k2 * log2N / eps + N * N + N
                eps_rows.append(
                    dict(
                        operator=r["operator"],
                        N=N,
                        kappa=kappa,
                        kappa_factor=kf,
                        kappa_scaled=k2,
                        eps=eps,
                        cg_iters_scaled=cg_it,
                        pcg_iters_scaled=pcg_it,
                        hhl_total_proxy=total,
                        hhl_total_vt_proxy=total_vt,
                        hhl_total_over_cg=total / (cg_it * N * log2N),
                        hhl_total_over_pcg=total / (pcg_it * N * log2N) if pm is not None else np.nan,
                    )
                )
    se = pd.DataFrame(eps_rows)
    se.to_csv(OUT / "V3_hhl_sensitivity.csv", index=False)

    base = d[(d.c_prep == 1.0) & (d.c_read == 1.0)]
    summary = []
    for _, r in base.iterrows():
        summary.append(
            dict(
                operator=r["operator"],
                N=int(r["N"]),
                kappa=float(r["kappa"]),
                cg_work_proxy=float(r["cg_work_proxy"]),
                pcg_work_proxy=float(r["pcg_work_proxy"]) if np.isfinite(r["pcg_work_proxy"]) else None,
                hhl_depth_proxy=float(r["hhl_depth_proxy"]),
                state_prep_proxy=float(r["state_prep_proxy"]),
                readout_proxy=float(r["readout_proxy"]),
                hhl_total_proxy=float(r["hhl_total_proxy"]),
                hhl_total_over_cg=float(r["hhl_total_over_cg"]),
                hhl_total_vt_over_cg=float(r["hhl_total_vt_over_cg"]),
                hhl_total_over_pcg=float(r["hhl_total_over_pcg"]) if np.isfinite(r["hhl_total_over_pcg"]) else None,
                hhl_total_over_cg_1e6=float(r["hhl_total_over_cg_1e6"]) if np.isfinite(r["hhl_total_over_cg_1e6"]) else None,
            )
        )

    sens_min = float(se.hhl_total_over_cg.min())
    sens_max = float(se.hhl_total_over_cg.max())
    pcg_ratio = float(base.hhl_total_over_pcg.min())
    matched_ratio = float(base.hhl_total_over_cg_1e6.dropna().min())
    pcg_gain = float((pcg.cg_iters_1e6 / pcg.pcg_iters).max())

    common.write_json(
        OUT / "V3_hhl_summary.json",
        dict(
            status="post hoc / exploratory (v4: PCG and precision/conditioning sweeps)",
            design="V4_DESIGN.md",
            eps=a.eps,
            prefactor_grid=PREFS,
            eps_grid=EPS_GRID,
            kappa_factors=KAPPA_FACTORS,
            baseline=dict(c_prep=1.0, c_read=1.0),
            pcg=pcg.to_dict("records"),
            summary=summary,
            sensitivity=dict(
                min_total_over_cg=sens_min,
                max_total_over_cg=sens_max,
                min_total_over_pcg=pcg_ratio,
                min_total_over_cg_at_1e6=matched_ratio,
                max_pcg_speedup_over_cg=pcg_gain,
            ),
            conclusion=(
                "At matched 1e-6 precision, Jacobi preconditioning reduces the measured 32x32 CG "
                f"iteration count by at most {pcg_gain:.2f}x. The charged HHL proxy remains "
                f"{matched_ratio:.1e}x or more above the matched-precision CG work proxy and "
                f"{pcg_ratio:.1e}x or more above the PCG proxy. Across eps in {EPS_GRID} and kappa factors "
                f"{KAPPA_FACTORS} the total/CG ratio ranges {sens_min:.1e} to {sens_max:.1e}. "
                "This is a gate-count argument, not a runtime measurement."
            ),
            caveats=[
                "No quantum hardware or quantum reconstruction simulation is used.",
                "The prefactors are dimensionless gate-count units, not seconds.",
                "The PCG baseline is measured on the 32x32 study operator only; the 128x128 row keeps the unpreconditioned CG count.",
                "The wavelet-FISTA matvecs in V3_wavelet.csv solve a different (nonlinear) problem and are not part of this ratio.",
            ],
        ),
    )
    print(base[["operator", "hhl_total_over_cg", "hhl_total_over_pcg"]].to_string(index=False))
    print(pcg.to_string(index=False))


if __name__ == "__main__":
    main()
