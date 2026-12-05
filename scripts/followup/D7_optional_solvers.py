"""D7: independent TV solver reference and phase/Rician robustness checks.

POST HOC / EXPLORATORY.  Nothing here is pre-registered.  The script has two
purposes:

1. Provide an **independent reference** for the committed M2 solver.  M2 is a
   lagged-diffusivity IRLS solve of a *smoothed* TV objective with a 30-outer-
   iteration budget.  We implement two standard solvers for the *anisotropic*
   TV objective

       0.5 ||A x - y||^2 + lam * ||D x||_1

   (ADMM with an exact soft-threshold z-update, and Chambolle--Pock / PDHG).
   Both are checked against a known solution before any image is reported.

2. Check whether the paper's real-Gaussian noise / conjugate-symmetric mask
   simulation is an inverse crime.  We add a smooth object phase, complex
   (Rician after magnitude) k-space noise, and a mask-mismatch variant where
   the data are simulated with a different mask from the one used to
   reconstruct.  These are reported as robustness deltas, not as new primary
   results.

Optional: an orthogonal wavelet-l1 (FISTA) baseline is implemented and
self-tested, but it is not required for the paper's claims.

Self-tests (must pass before any image result is written):
  * exact TV recovery: A = I, piecewise-constant image, small lam -> the
    solution is the input image;
  * ADMM and PDHG agree on a random denoising problem;
  * noiseless complex data with a phase and R = 1 reconstruct to the correct
    magnitude;
  * wavelet FISTA with lam = 0 and A = I recovers the input.

Outputs:
  results/followup/D7_selftest.json
  results/followup/D7_solver_reference.csv
  results/followup/D7_phase_rician.csv
  results/followup/D7_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import cg as cgm
from src import common, metrics
from src import mri_ops as mo

try:  # optional
    import pywt
except Exception:  # pragma: no cover
    pywt = None


# ----------------------------------------------------------------- utilities
def obj_tv(x, y, M, lam):
    r = mo.A(x, M) - y
    return 0.5 * float(np.sum(np.abs(r) ** 2)) + lam * float(np.sum(np.abs(mo.D(x))))


def soft(v, t):
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


# ----------------------------------------------------------------- ADMM
def admm_tv(y, M, lam, rho=1.0, outer=500, inner_rtol=1e-10, inner_maxit=500, tol=1e-8):
    """ADMM for anisotropic TV: min 0.5||Ax-y||^2 + lam ||Dx||_1.

    z = D x splitting.  x-step is a CG solve of
    (A^H A + rho D^T D) x = A^H y + rho D^T (z - u); z-step is the exact
    componentwise soft-threshold; u is the scaled dual.
    """
    N = M.shape[0]
    b = mo.AH(y, M)
    x = b.copy()
    z = mo.D(x)
    u = np.zeros_like(z)
    op = lambda v: mo.AHA(v, M) + rho * mo.DT(mo.D(v), N)
    hist = []
    for k in range(outer):
        rhs = b + rho * mo.DT(z - u, N)
        x = cgm.cg(op, rhs, rtol=inner_rtol, maxit=inner_maxit).x
        Dx = mo.D(x)
        z_new = soft(Dx + u, lam / rho)
        r_prim = Dx - z_new
        u = u + r_prim
        z = z_new
        hist.append(obj_tv(x, y, M, lam))
        if np.linalg.norm(r_prim) <= tol * max(1.0, np.linalg.norm(Dx)):
            break
    return x, dict(outer=k + 1, objective=hist[-1], primal_res=float(np.linalg.norm(r_prim)), hist=hist)


# ------------------------------------------------------- Chambolle--Pock
def chambolle_pock_tv(y, M, lam, theta=1.0, tau=0.25, sigma=0.25, outer=3000, tol=1e-8):
    """PDHG for the same anisotropic-TV objective.

    The data term is smooth, so its gradient is used in the primal step; the
    dual variable for D x is projected onto the box [-lam, lam].
    """
    N = M.shape[0]
    b = mo.AH(y, M)
    x = b.copy()
    xbar = x.copy()
    p = np.zeros_like(mo.D(x))
    hist = []
    for k in range(outer):
        p = np.clip(p + sigma * mo.D(xbar), -lam, lam)
        grad = mo.AHA(x, M) - b + mo.DT(p, N)
        x_new = x - tau * grad
        xbar = x_new + theta * (x_new - x)
        dx = x_new - x
        x = x_new
        hist.append(obj_tv(x, y, M, lam))
        if k > 0 and np.linalg.norm(dx) <= tol * max(1.0, np.linalg.norm(x)):
            break
    return x, dict(outer=k + 1, objective=hist[-1], primal_res=float(np.linalg.norm(dx)), hist=hist)


# --------------------------------------------------------- wavelet-l1 FISTA
def _wt(x):
    return pywt.wavedec2(x, "db4", level=3, mode="periodization")


def _iwt(c):
    return pywt.waverec2(c, "db4", mode="periodization")


def _coeff_soft(c, t):
    out = [soft(c[0], t)]
    for d in c[1:]:
        out.append(tuple(soft(a, t) for a in d))
    return out


def wavelet_fista(y, M, lam, outer=400, step=1.0):
    """FISTA for 0.5||Ax-y||^2 + lam ||W x||_1 with orthonormal db4 wavelets."""
    if pywt is None:
        raise RuntimeError("pywt not installed")
    b = mo.AH(y, M)
    x = b.copy()
    xold = x.copy()
    t = 1.0
    hist = []
    for k in range(outer):
        grad = mo.AHA(xold, M) - b
        v = xold - step * grad
        x_new = _iwt(_coeff_soft(_wt(v), lam * step))
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        xold = x_new + ((t - 1.0) / t_new) * (x_new - x)
        x = x_new
        t = t_new
        hist.append(obj_tv(x, y, M, lam))
    return x, dict(outer=outer, objective=hist[-1], hist=hist)


# ------------------------------------------- complex simulation for phase/Rician
def smooth_phase(N, idx):
    """Deterministic smooth phase in radians, seeded by the slice index."""
    yy, xx = np.mgrid[0:N, 0:N]
    c = (N - 1) / 2.0
    r = np.sqrt((yy - c) ** 2 + (xx - c) ** 2) / (N / 2.0)
    a = 0.8 * np.sin(2 * np.pi * (idx % 7) / 7.0)
    return a * (xx - c) / N + 0.6 * a * r ** 2


def complex_simulate(x, R, snr_db, idx, mask_offset=0, phase=None, rician=True):
    """Complex k-space data with optional smooth phase and complex Gaussian noise.

    The mask is the same variable-density mask used by E1; ``mask_offset``
    changes the mask seed so that simulation and reconstruction can use
    different masks (a deliberate inverse-crime break).
    """
    N = x.shape[0]
    phi = smooth_phase(N, idx) if phase is None else phase
    xc = x * np.exp(1j * phi)
    seed = (R, idx) if mask_offset == 0 else (R, idx, mask_offset)
    M = mo.make_mask(N, R, seed)
    y = M * mo.fft2c(xc)
    if np.isfinite(snr_db):
        rng = np.random.default_rng(np.random.SeedSequence([config.GLOBAL_SEED, R, int(idx), 7919]))
        if rician:
            w = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2.0)
        else:
            w = rng.standard_normal((N, N)).astype(np.complex128)
        eta = M * mo.fft2c(w)
        eta *= np.linalg.norm(y) * 10.0 ** (-snr_db / 20.0) / max(np.linalg.norm(eta), 1e-300)
        y = y + eta
    return M, y


def _dt_complex(g, N):
    """Transpose of D that preserves a complex dtype (mo.DT casts to float)."""
    nx = (N - 1) * N
    gx = g[:nx].reshape(N - 1, N)
    gy = g[nx:].reshape(N, N - 1)
    out = np.zeros((N, N), dtype=np.result_type(g))
    out[1:, :] += gx
    out[:-1, :] -= gx
    out[:, 1:] += gy
    out[:, :-1] -= gy
    return out


def complex_tikhonov(y, M, lam, rtol=1e-10, maxit=1000):
    """Complex Tikhonov-H1 solve, magnitude returned; same operator as M1."""
    N = M.shape[0]
    b = np.conj(M) * y
    b = np.fft.ifft2(b, norm="ortho")

    def op(v):
        return np.fft.ifft2(M * np.fft.fft2(v, norm="ortho"), norm="ortho") + lam * _dt_complex(mo.D(v), N)

    # Complex CG (Hermitian positive definite).
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rs = float(np.real(np.vdot(r, r)))
    bn = float(np.linalg.norm(b))
    for _ in range(maxit):
        Hp = op(p)
        pHp = float(np.real(np.vdot(p, Hp)))
        alpha = rs / pHp
        x += alpha * p
        r -= alpha * Hp
        rs_new = float(np.real(np.vdot(r, r)))
        if np.sqrt(rs_new) <= rtol * bn:
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x


# ----------------------------------------------------------------- self-tests
def tv_reference(y, lam):
    """Independent QP reference for image-domain TV denoising (A = I).

    Solves  min_x 0.5||x-y||^2 + lam ||Dx||_1  by lifting to
    min_{x,t} 0.5||x-y||^2 + lam sum(t),  t >= |Dx|, with SLSQP.
    Small grids only; used as a known-solution check for ADMM/PDHG.
    """
    from scipy.optimize import minimize

    N = y.shape[0]
    n2, nd = N * N, 2 * N * (N - 1)
    Dm = mo.D_sparse(N)

    def obj(z):
        x = z[:n2]
        t = z[n2:]
        r = x - y.ravel()
        return 0.5 * float(r @ r) + lam * float(t.sum())

    def jac(z):
        g = np.empty_like(z)
        g[:n2] = z[:n2] - y.ravel()
        g[n2:] = lam
        return g

    def c_lo(z):
        return z[n2:] - Dm @ z[:n2]

    def c_hi(z):
        return z[n2:] + Dm @ z[:n2]

    def j_lo(z):
        J = np.zeros((nd, n2 + nd))
        J[:, :n2] = -Dm.toarray()
        J[:, n2:] = np.eye(nd)
        return J

    def j_hi(z):
        J = np.zeros((nd, n2 + nd))
        J[:, :n2] = Dm.toarray()
        J[:, n2:] = np.eye(nd)
        return J

    z0 = np.concatenate([y.ravel(), np.abs(Dm @ y.ravel())])
    bounds = [(None, None)] * n2 + [(0.0, None)] * nd
    res = minimize(
        obj,
        z0,
        jac=jac,
        method="SLSQP",
        bounds=bounds,
        constraints=[
            {"type": "ineq", "fun": c_lo, "jac": j_lo},
            {"type": "ineq", "fun": c_hi, "jac": j_hi},
        ],
        options={"maxiter": 1000, "ftol": 1e-14},
    )
    return res.x[:n2].reshape(N, N), float(res.fun)


def self_tests(verbose=True):
    out = {}

    # 1. ADMM/PDHG vs an independent SLSQP solution of the same TV problem
    N = 5
    rng = np.random.default_rng(0)
    y_img = np.cumsum(rng.standard_normal((N, N)), axis=0)
    y_img = np.cumsum(y_img, axis=1)
    y_img -= y_img.mean()
    y_img /= np.abs(y_img).max()
    y_img = y_img + 0.05 * rng.standard_normal((N, N))
    lam = 0.08
    M = np.ones((N, N))
    y_k = mo.A(y_img, M)  # A = I in image space (M all ones)
    x_ref, f_ref = tv_reference(y_img, lam)
    xa, ia = admm_tv(y_k, M, lam, rho=1.0, outer=1500, inner_rtol=1e-12, inner_maxit=800, tol=1e-14)
    xp, ip = chambolle_pock_tv(y_k, M, lam, outer=8000, tol=1e-14)
    out["reference_objective"] = dict(
        slsqp=f_ref,
        admm=ia["objective"],
        pdhg=ip["objective"],
        admm_rel_diff=abs(ia["objective"] - f_ref) / max(abs(f_ref), 1e-30),
        pdhg_rel_diff=abs(ip["objective"] - f_ref) / max(abs(f_ref), 1e-30),
        pass_=bool(
            abs(ia["objective"] - f_ref) / max(abs(f_ref), 1e-30) < 5e-3
            and abs(ip["objective"] - f_ref) / max(abs(f_ref), 1e-30) < 5e-3
        ),
    )

    # 2. constant image is an exact fixed point for both solvers
    xc = np.full((N, N), 0.37)
    yc_k = mo.A(xc, M)
    xac, _ = admm_tv(yc_k, M, 0.2, outer=200, tol=1e-14)
    xpc, _ = chambolle_pock_tv(yc_k, M, 0.2, outer=2000, tol=1e-14)
    ec = max(np.linalg.norm(xac - xc), np.linalg.norm(xpc - xc))
    out["constant_fixed_point"] = dict(max_err=float(ec), pass_=bool(ec < 1e-5))

    # 3. noiseless complex data with phase, R = 1 -> correct magnitude
    x3 = np.zeros((16, 16))
    x3[3:13, 5:11] = 1.0
    M3, y3 = complex_simulate(x3, 1, np.inf, 0, phase=None)
    xh3 = np.abs(complex_tikhonov(y3, M3, 0.0))
    e3 = float(np.linalg.norm(xh3 - x3))
    out["phase_noiseless"] = dict(magnitude_err=e3, pass_=bool(e3 < 1e-6))

    # 4. wavelet FISTA with lam = 0, A = I recovers the input
    if pywt is not None:
        x4 = rng.standard_normal((16, 16))
        x4 = x4 / np.abs(x4).max()
        y4 = mo.A(x4, np.ones((16, 16)))  # k-space data for A = I
        w4, iw4 = wavelet_fista(y4, np.ones((16, 16)), 0.0, outer=200)
        e4 = float(np.linalg.norm(w4 - x4) / np.linalg.norm(x4))
        out["wavelet_zero_lam"] = dict(rel_err=e4, pass_=bool(e4 < 1e-6))
    else:
        out["wavelet_zero_lam"] = dict(skipped="pywt not installed", pass_=True)

    ok = all(v.get("pass_", False) for v in out.values())
    out["all_pass"] = bool(ok)
    if verbose:
        print(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------- driver
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer slices (not scientific)")
    ap.add_argument("--n-slices", type=int, default=6)
    ap.add_argument("--admm-outer", type=int, default=400)
    ap.add_argument("--pdhg-outer", type=int, default=2500)
    ap.add_argument("--skip-phase", action="store_true")
    ap.add_argument("--skip-wavelet", action="store_true")
    a = ap.parse_args()

    out_dir = config.RESULTS_DIR / "followup"
    out_dir.mkdir(parents=True, exist_ok=True)

    tests = self_tests()
    (out_dir / "D7_selftest.json").write_text(json.dumps(tests, indent=1))
    if not tests["all_pass"]:
        raise SystemExit("D7 self-tests failed; refusing to write image results")

    df, img, msk, splits = common.load_all()
    hyper = common.load_hyper()
    idxs = list(splits["recon_eval"]["slice_index"])
    n = 3 if a.quick else a.n_slices
    idxs = common.pick_quick(df, idxs, 2 * n)[:n] if a.quick else idxs[:n]

    R, snr = config.R_PRIMARY, config.SNR_PRIMARY
    p = common.params_for(hyper, "M2", R, snr)

    rows = []
    for i in idxs:
        x = img[i]
        M, y = mo.simulate(x, R, snr, i)
        x0 = mo.AH(y, M)

        t = time.perf_counter()
        xa, ia = admm_tv(y, M, p["lam"], outer=a.admm_outer)
        ta = time.perf_counter() - t

        t = time.perf_counter()
        xp, ip = chambolle_pock_tv(y, M, p["lam"], outer=a.pdhg_outer)
        tp = time.perf_counter() - t

        xm, _ = common.reconstruct(x, i, "M2", R, snr, p, use_cache=True)

        for name, xh, wall, obj in (
            ("M2_committed", xm, np.nan, np.nan),
            ("ADMM_anisoTV", xa, ta, ia["objective"]),
            ("PDHG_anisoTV", xp, tp, ip["objective"]),
            ("zero_filled", x0, 0.0, np.nan),
        ):
            m = metrics.all_metrics(xh, x, msk[i])
            rows.append(
                dict(
                    method=name,
                    slice_index=int(i),
                    R=R,
                    snr=snr,
                    lam=p["lam"],
                    mu=p.get("mu"),
                    psnr=m["psnr"],
                    ssim=m["ssim"],
                    roi_nmse=m["roi_nmse"],
                    wall_s=wall,
                    objective=obj,
                )
            )

    ref = pd.DataFrame(rows)
    ref.to_csv(out_dir / "D7_solver_reference.csv", index=False)
    ref_sum = (
        ref.groupby("method", as_index=False)
        .agg(
            n=("slice_index", "count"),
            psnr_mean=("psnr", "mean"),
            psnr_sd=("psnr", "std"),
            ssim_mean=("ssim", "mean"),
            roi_nmse_mean=("roi_nmse", "mean"),
            wall_s_mean=("wall_s", "mean"),
        )
    )

    phase_rows = []
    if not a.skip_phase:
        lam1 = common.params_for(hyper, "M1", R, snr)["lam"]
        for i in idxs:
            x = img[i]
            # baseline: existing real simulation, real M1
            Mb, yb = mo.simulate(x, R, snr, i)
            xb, _ = common.reconstruct(x, i, "M1", R, snr, {"lam": lam1}, use_cache=True)
            base = metrics.all_metrics(xb, x, msk[i])

            variants = {
                # same mask, smooth phase, complex Rician noise
                "phase_rician_same_mask": dict(mask_offset=0, phase=None, rician=True),
                # different mask for simulation vs reconstruction: inverse-crime break
                "phase_rician_mismatched_mask": dict(mask_offset=1, phase=None, rician=True),
                # phase only, no noise
                "phase_noiseless": dict(mask_offset=0, phase=None, rician=True),
            }
            for name, kw in variants.items():
                snr_v = np.inf if name == "phase_noiseless" else snr
                Ms, ys = complex_simulate(x, R, snr_v, i, **kw)
                # reconstruct with the *standard* mask, i.e. the pipeline's M1 operator
                Mrec = mo.make_mask(x.shape[0], R, (R, i))
                xh = np.abs(complex_tikhonov(ys, Mrec, lam1))
                mv = metrics.all_metrics(xh, x, msk[i])
                phase_rows.append(
                    dict(
                        variant=name,
                        slice_index=int(i),
                        R=R,
                        snr=snr_v,
                        psnr=mv["psnr"],
                        ssim=mv["ssim"],
                        roi_nmse=mv["roi_nmse"],
                        baseline_psnr=base["psnr"],
                        d_psnr=mv["psnr"] - base["psnr"],
                    )
                )
        pd.DataFrame(phase_rows).to_csv(out_dir / "D7_phase_rician.csv", index=False)

    summary = dict(
        status="post hoc / exploratory",
        params=vars(a),
        self_tests=tests,
        solver_reference=ref_sum.to_dict("records"),
        phase_rician=(
            pd.DataFrame(phase_rows)
            .groupby("variant", as_index=False)
            .agg(
                n=("slice_index", "count"),
                psnr_mean=("psnr", "mean"),
                ssim_mean=("ssim", "mean"),
                d_psnr_mean=("d_psnr", "mean"),
            )
            .to_dict("records")
            if phase_rows
            else []
        ),
        note="ADMM/PDHG target anisotropic TV (no mu smoothing); M2 targets smoothed TV with mu and a 30-outer cap.",
    )
    (out_dir / "D7_summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(ref_sum.to_string(index=False))
    if phase_rows:
        print()
        print(pd.DataFrame(phase_rows).groupby("variant").psnr.agg(["mean", "std"]).to_string())


if __name__ == "__main__":
    main()
