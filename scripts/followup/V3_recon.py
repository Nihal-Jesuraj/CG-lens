"""V3 reconstruction follow-ups: wavelet-l1, M2*, matched-lambda TV, high R.

POST HOC / EXPLORATORY for v3.  The design is ``V3_DESIGN.md``, committed before
this script was run.  Nothing here changes the frozen v2 primary files or the
``paper-v2`` tag.

Stages
------
``m2tune``
    Re-tune M2 with ``mu = 1e-1`` included.  For R = 2, 4, 6, 8 this reads the
    already-run D2 summary (same rule); for R = 12 and 16 it runs the tune.
    Also tunes M1 for the new R values.  Writes ``V3_m2_tuning.csv`` and
    ``V3_highR_tuning.csv``.
``wavelet``
    Tune wavelet-l1 lambda on ``recon_val`` with the M2 edge rule, then evaluate
    all 79 ``recon_eval`` slices.  Writes ``V3_wavelet_tuning.csv``,
    ``V3_wavelet.csv`` and ``V3_wavelet_summary.json``.
``m2star``
    Select K per (R, SNR) on ``recon_val`` by mean validation PSNR, freeze it,
    then evaluate ``recon_eval`` at K, 3, 5 and 30.  Writes
    ``V3_m2star_selection.csv``, ``V3_m2star.csv`` and
    ``V3_m2star_summary.json``.
``matched``
    Tune ADMM and PDHG lambda on ``recon_val`` per (R, 25 dB) with the M2 grid
    and edge rule, then evaluate all 79 slices.  Writes
    ``V3_matched_tuning.csv``, ``V3_matched_solvers.csv`` and
    ``V3_matched_summary.json``.
``highR``
    Reconstruct M0/M1/M2*/wavelet at R = 12 and 16, 25 dB.  Classification is a
    separate stage because it needs the 294-slice E4 pool.
``all``
    ``m2tune``, ``wavelet``, ``m2star``, ``matched`` and ``highR`` in order.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import common, metrics, recon
from src import mri_ops as mo
from src import wavelet as wv
from experiments.tune import tune_cell, _extend
from scripts.followup.D7_optional_solvers import admm_tv, chambolle_pock_tv

OUT = config.RESULTS_DIR / "followup"
WAVE_LAMS = [10.0 ** e for e in np.arange(-4.0, 0.01, 0.5)]
ADMM_OUTER = 400
PDHG_OUTER = 2500
HIGH_R = [12, 16]


def _load():
    global IMG, MSK
    df, IMG, MSK, splits = common.load_all()
    return df, splits


def _settings(cap):
    return dict(
        inner_rtol=config.CG_RTOL,
        inner_maxit=config.CG_MAXIT,
        outer_tol=config.IRLS_OUTER_TOL,
        outer_maxit=int(cap),
    )


# ------------------------------------------------------------------ M2 tuning
def tune_m2_v3(n_jobs: int, quick: bool) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Return (params, tuning rows, high-R tuning rows)."""
    df, splits = _load()
    val = list(splits["recon_val"]["slice_index"])
    if quick:
        val = common.pick_quick(df, val, 4)
    hyper = common.load_hyper()
    rows, high_rows, params = [], [], {}

    # R = 2..8: D2 already applied the same mu=1e-1 re-tuning on the same val set.
    d2_path = OUT / "D2_summary.json"
    d2 = json.loads(d2_path.read_text())["summary"] if d2_path.exists() else []
    d2_by = {(int(r["R"]), ("inf" if str(r["snr"]) == "inf" else float(r["snr"]))): r for r in d2}
    Rs = [config.R_PRIMARY] if quick else list(config.R_LIST)
    snrs = [config.SNR_PRIMARY] if quick else list(config.SNR_LIST)
    high_rs = [] if quick else HIGH_R
    for R in Rs:
        for snr in snrs:
            key = (R, "inf" if not math.isfinite(snr) else snr)
            if key in d2_by and not quick:
                r = d2_by[key]
                params[(R, snr)] = dict(lam=float(r["extended_lam"]), mu=float(r["extended_mu"]))
                rows.append(
                    dict(
                        R=R,
                        snr=("inf" if not math.isfinite(snr) else snr),
                        lam=float(r["extended_lam"]),
                        mu=float(r["extended_mu"]),
                        psnr_val=float(r["extended_psnr"]),
                        committed_lam=float(r["committed_lam"]),
                        committed_mu=float(r["committed_mu"]),
                        committed_psnr=float(r["committed_psnr"]),
                        delta_psnr=float(r["delta_psnr"]),
                        source="D2_summary.json",
                    )
                )
            else:
                mus = sorted(set(config.M2_MUS) | {1e-1})
                best, cell = tune_cell("M2", R, snr, val, IMG, config.M2_LAMBDAS, mus, n_jobs)
                params[(R, snr)] = dict(lam=float(best["lam"]), mu=float(best["mu"]))
                rows.extend(cell)
                rows.append(
                    dict(
                        R=R,
                        snr=("inf" if not math.isfinite(snr) else snr),
                        lam=best["lam"],
                        mu=best["mu"],
                        psnr_val=best["psnr_mean"],
                        source="V3 tune",
                    )
                )

    # New high-R cells.
    for R in high_rs:
        for snr in config.SNR_LIST:
            print(f"V3 tuning M2 R={R} SNR={snr}", flush=True)
            mus = sorted(set(config.M2_MUS) | {1e-1})
            best, cell = tune_cell("M2", R, snr, val, IMG, config.M2_LAMBDAS, mus, n_jobs)
            params[(R, snr)] = dict(lam=float(best["lam"]), mu=float(best["mu"]))
            high_rows.extend(cell)
            high_rows.append(
                dict(
                    method="M2",
                    R=R,
                    snr=("inf" if not math.isfinite(snr) else snr),
                    lam=best["lam"],
                    mu=best["mu"],
                    psnr_val=best["psnr_mean"],
                    source="V3 tune",
                )
            )
            print(f"V3 tuning M1 R={R} SNR={snr}", flush=True)
            best1, cell1 = tune_cell("M1", R, snr, val, IMG, config.M1_LAMBDAS, [None], n_jobs)
            high_rows.extend(cell1)
            high_rows.append(
                dict(
                    method="M1",
                    R=R,
                    snr=("inf" if not math.isfinite(snr) else snr),
                    lam=best1["lam"],
                    mu=np.nan,
                    psnr_val=best1["psnr_mean"],
                    source="V3 tune",
                )
            )

    tune_df = pd.DataFrame(rows)
    high_df = pd.DataFrame(high_rows)
    tune_df.to_csv(OUT / "V3_m2_tuning.csv", index=False)
    high_df.to_csv(OUT / "V3_highR_tuning.csv", index=False)
    common.write_json(
        OUT / "V3_m2_tuning_summary.json",
        dict(
            status="post hoc / exploratory (v3 design committed before run)",
            design="V3_DESIGN.md",
            params={f"R{R}_SNR{'inf' if not math.isfinite(s) else int(s)}": v for (R, s), v in params.items()},
        ),
    )
    return params, tune_df, high_df


def load_v3_params() -> dict:
    p = OUT / "V3_m2_tuning_summary.json"
    if not p.exists():
        raise SystemExit("run --stage m2tune first")
    d = json.loads(p.read_text())["params"]
    out = {}
    for k, v in d.items():
        # key R{R}_SNR{...}
        R = int(k.split("_")[0][1:])
        s = k.split("_SNR")[1]
        snr = math.inf if s == "inf" else float(s)
        out[(R, snr)] = v
    return out


def m1_params_for(R, snr):
    if R in config.R_LIST:
        hyper = common.load_hyper()
        return common.params_for(hyper, "M1", R, snr)
    p = OUT / "V3_highR_tuning.csv"
    d = pd.read_csv(p)
    if math.isfinite(snr):
        sub = d[(d.method == "M1") & (d.R == R)]
        sub = sub[pd.to_numeric(sub.snr, errors="coerce") == float(snr)]
    else:
        sub = d[(d.method == "M1") & (d.R == R) & (d.snr.astype(str) == "inf")]
    if sub.empty:
        raise SystemExit(f"M1 params missing for R={R} SNR={snr}")
    r = sub.iloc[-1]
    return dict(lam=float(r["lam"]))


# ------------------------------------------------------------------ wavelet
def wavelet_one(i, x, mask, R, snr, lam, split):
    M, y = mo.simulate(x, R, snr, i)
    t0 = time.perf_counter()
    xh, info = wv.fista(y, M, lam, outer=400, rtol=1e-6)
    wall = time.perf_counter() - t0
    m = metrics.all_metrics(xh, x, mask)
    return dict(
        slice_index=int(i),
        R=int(R),
        snr=("inf" if not math.isfinite(snr) else float(snr)),
        lam=float(lam),
        split=split,
        **m,
        iters=int(info["iters"]),
        matvecs=int(info["matvecs"]),
        converged=bool(info["converged"]),
        wall_s=float(wall),
    )


def tune_wavelet_cell(R, snr, idxs, n_jobs):
    evaluated, rows, grid = {}, [], list(WAVE_LAMS)
    tried = set()
    for rnd in range(config.EDGE_MAX_EXTENSIONS + 1):
        grid = sorted(set(grid) - tried)
        if not grid:
            break
        out = Parallel(n_jobs=n_jobs)(
            delayed(wavelet_one)(i, IMG[i], MSK[i], R, snr, lam, "recon_val") for lam in grid for i in idxs
        )
        d = pd.DataFrame(out)
        rows.extend(out)
        for lam, g in d.groupby("lam"):
            evaluated[float(lam)] = float(g.psnr.mean())
        tried.update(float(x) for x in grid)
        best = max(evaluated, key=evaluated.get)
        lo, hi = min(evaluated), max(evaluated)
        if best == lo:
            new = _extend(sorted(evaluated), "low")
        elif best == hi:
            new = _extend(sorted(evaluated), "high")
        else:
            break
        grid = new
        print(f"  wavelet edge: R={R} SNR={snr} best={best:.3g} -> {new}", flush=True)
    best = max(evaluated, key=evaluated.get)
    return float(best), float(evaluated[best]), rows


def run_wavelet(n_jobs: int, quick: bool) -> None:
    df, splits = _load()
    val = list(splits["recon_val"]["slice_index"])
    ev = list(splits["recon_eval"]["slice_index"])
    if quick:
        val = common.pick_quick(df, val, 4)
        ev = ev[:6]
    Rs = [config.R_PRIMARY] if quick else list(config.R_LIST) + HIGH_R
    snrs = [config.SNR_PRIMARY] if quick else list(config.SNR_LIST)
    best, tune_rows, eval_rows = {}, [], []
    for R in Rs:
        for snr in snrs:
            print(f"V3 wavelet tune R={R} SNR={snr} on {len(val)} val slices", flush=True)
            lam, psnr_val, rows = tune_wavelet_cell(R, snr, val, n_jobs)
            best[(R, snr)] = (lam, psnr_val)
            tune_rows.extend(rows)
            print(f"V3 wavelet eval R={R} SNR={snr} lam={lam:.3g}", flush=True)
            eval_rows.extend(
                Parallel(n_jobs=n_jobs)(delayed(wavelet_one)(i, IMG[i], MSK[i], R, snr, lam, "recon_eval") for i in ev)
            )
    pd.DataFrame(tune_rows).to_csv(OUT / "V3_wavelet_tuning.csv", index=False)
    evdf = pd.DataFrame(eval_rows)
    evdf.to_csv(OUT / "V3_wavelet.csv", index=False)
    summary = (
        evdf.groupby(["R", "snr"], as_index=False)
        .agg(
            n=("slice_index", "count"),
            psnr_mean=("psnr", "mean"),
            psnr_sd=("psnr", "std"),
            ssim_mean=("ssim", "mean"),
            roi_nmse_mean=("roi_nmse", "mean"),
            iters_mean=("iters", "mean"),
            matvecs_mean=("matvecs", "mean"),
            wall_s_mean=("wall_s", "mean"),
        )
        .to_dict("records")
    )
    common.write_json(
        OUT / "V3_wavelet_summary.json",
        dict(
            status="post hoc / exploratory (v3 design committed before run)",
            design="V3_DESIGN.md",
            wavelet=wv.WAVELET,
            level=wv.LEVEL,
            lambda_grid=WAVE_LAMS,
            best={f"R{R}_SNR{'inf' if not math.isfinite(s) else int(s)}": dict(lam=float(v[0]), psnr_val=float(v[1])) for (R, s), v in best.items()},
            summary=summary,
        ),
    )
    print(pd.DataFrame(summary).to_string(index=False))


# ------------------------------------------------------------------ M2*
def m2_val_iterates(i, x, R, snr, params):
    M, y = mo.simulate(x, R, snr, i)
    xh, info = recon.tv_irls_cg(
        y,
        M,
        params["lam"],
        params["mu"],
        inner_rtol=config.CG_RTOL,
        inner_maxit=config.CG_MAXIT,
        outer_tol=config.IRLS_OUTER_TOL,
        outer_maxit=config.IRLS_OUTER_MAX,
        store_iterates=True,
    )
    return [float(metrics.psnr(it, x)) for it in info["iterates"]]


def select_k(psnr_by_k: np.ndarray, tol: float = 0.01) -> int:
    """Max mean PSNR; tie-break toward the smaller K within tol."""
    best = float(np.max(psnr_by_k))
    candidates = np.flatnonzero(psnr_by_k >= best - tol)
    return int(candidates[0])


def m2_eval_one(i, x, mask, R, snr, params, cap):
    xh, meta = common.reconstruct(
        x, i, "M2", R, snr, params, settings=_settings(cap), use_cache=True, tag="V3_m2star"
    )
    m = metrics.all_metrics(xh, x, mask)
    return dict(
        slice_index=int(i),
        R=int(R),
        snr=("inf" if not math.isfinite(snr) else float(snr)),
        outer_cap=int(cap),
        **m,
        matvecs=int(meta["matvecs"]),
        outer_iters=int(meta["outer_iters"]),
        wall_s=float(meta["wall_s"]),
        converged=bool(meta["converged"]),
    )


def run_m2star(n_jobs: int, quick: bool) -> None:
    df, splits = _load()
    val = list(splits["recon_val"]["slice_index"])
    ev = list(splits["recon_eval"]["slice_index"])
    if quick:
        val = common.pick_quick(df, val, 4)
        ev = ev[:6]
    params = load_v3_params()
    Rs = [config.R_PRIMARY] if quick else list(config.R_LIST) + HIGH_R
    snrs = [config.SNR_PRIMARY] if quick else list(config.SNR_LIST)
    selection, evrows = [], []
    for R in Rs:
        for snr in snrs:
            print(f"V3 M2* validation R={R} SNR={snr} on {len(val)} slices", flush=True)
            curves = Parallel(n_jobs=n_jobs)(
                delayed(m2_val_iterates)(i, IMG[i], R, snr, params[(R, snr)]) for i in val
            )
            maxk = max(len(c) for c in curves)
            mean = np.full(maxk, np.nan)
            for k in range(maxk):
                vals = [c[k] for c in curves if len(c) > k]
                if vals:
                    mean[k] = float(np.mean(vals))
            kstar = select_k(mean)
            for k, v in enumerate(mean):
                selection.append(
                    dict(
                        R=R,
                        snr=("inf" if not math.isfinite(snr) else float(snr)),
                        K=k,
                        val_psnr_mean=v,
                        selected=(k == kstar),
                    )
                )
            caps = sorted(set([kstar, 3, 5, config.IRLS_OUTER_MAX]))
            print(f"V3 M2* eval R={R} SNR={snr} K*={kstar}", flush=True)
            for cap in caps:
                evrows.extend(
                    Parallel(n_jobs=n_jobs)(
                        delayed(m2_eval_one)(i, IMG[i], MSK[i], R, snr, params[(R, snr)], cap) for i in ev
                    )
                )
    pd.DataFrame(selection).to_csv(OUT / "V3_m2star_selection.csv", index=False)
    d = pd.DataFrame(evrows)
    d.to_csv(OUT / "V3_m2star.csv", index=False)
    summary = (
        d.groupby(["R", "snr", "outer_cap"], as_index=False)
        .agg(
            n=("slice_index", "count"),
            psnr_mean=("psnr", "mean"),
            psnr_sd=("psnr", "std"),
            ssim_mean=("ssim", "mean"),
            roi_nmse_mean=("roi_nmse", "mean"),
            matvecs_mean=("matvecs", "mean"),
            wall_s_mean=("wall_s", "mean"),
            converged_rate=("converged", "mean"),
        )
        .to_dict("records")
    )
    common.write_json(
        OUT / "V3_m2star_summary.json",
        dict(
            status="post hoc / exploratory (v3 design committed before run)",
            design="V3_DESIGN.md",
            selection="K* per (R, SNR) by mean recon_val PSNR; tie-break smallest K within 0.01 dB",
            params={f"R{R}_SNR{'inf' if not math.isfinite(s) else int(s)}": v for (R, s), v in params.items()},
            summary=summary,
        ),
    )
    print(pd.DataFrame(summary).to_string(index=False))


# ------------------------------------------------------------------ matched lambda
def matched_one(i, x, mask, R, snr, lam, solver):
    M, y = mo.simulate(x, R, snr, i)
    t0 = time.perf_counter()
    if solver == "ADMM":
        xh, info = admm_tv(y, M, lam, outer=ADMM_OUTER)
    else:
        xh, info = chambolle_pock_tv(y, M, lam, outer=PDHG_OUTER)
    wall = time.perf_counter() - t0
    m = metrics.all_metrics(xh, x, mask)
    return dict(
        slice_index=int(i),
        R=int(R),
        snr=("inf" if not math.isfinite(snr) else float(snr)),
        solver=solver,
        lam=float(lam),
        split="recon_eval",
        **m,
        outer=int(info["outer"]),
        objective=float(info["objective"]),
        wall_s=float(wall),
    )


def tune_matched_cell(R, snr, idxs, n_jobs):
    evaluated, rows, grid, tried = {}, [], list(config.M2_LAMBDAS), set()
    for rnd in range(config.EDGE_MAX_EXTENSIONS + 1):
        grid = sorted(set(grid) - tried)
        if not grid:
            break
        jobs = [(i, lam, s) for s in ("ADMM", "PDHG") for lam in grid for i in idxs]
        out = Parallel(n_jobs=n_jobs)(
            delayed(matched_one)(i, IMG[i], MSK[i], R, snr, lam, s) for i, lam, s in jobs
        )
        for row in out:
            row["split"] = "recon_val"
        d = pd.DataFrame(out)
        rows.extend(out)
        for (s, lam), g in d.groupby(["solver", "lam"]):
            evaluated[(s, float(lam))] = float(g.psnr.mean())
        tried.update((s, float(lam)) for s in ("ADMM", "PDHG") for lam in grid)
        new, done = set(), True
        for s in ("ADMM", "PDHG"):
            sub = {lam: v for (ss, lam), v in evaluated.items() if ss == s}
            best = max(sub, key=sub.get)
            lo, hi = min(sub), max(sub)
            if best == lo:
                new.update(_extend(sorted(sub), "low"))
                done = False
            elif best == hi:
                new.update(_extend(sorted(sub), "high"))
                done = False
        if done:
            break
        grid = sorted(new)
        print(f"  matched edge: R={R} SNR={snr} -> {grid}", flush=True)
    best = {s: max(((lam, v) for (ss, lam), v in evaluated.items() if ss == s), key=lambda t: t[1]) for s in ("ADMM", "PDHG")}
    return best, rows


def run_matched(n_jobs: int, quick: bool) -> None:
    df, splits = _load()
    val = list(splits["recon_val"]["slice_index"])
    ev = list(splits["recon_eval"]["slice_index"])
    if quick:
        val = common.pick_quick(df, val, 4)
        ev = ev[:6]
    Rs = [config.R_PRIMARY] if quick else list(config.R_LIST)
    snr = config.SNR_PRIMARY
    tuning, evrows, best_all = [], [], {}
    for R in Rs:
        print(f"V3 matched tune R={R} SNR={snr} on {len(val)} val slices", flush=True)
        best, rows = tune_matched_cell(R, snr, val, n_jobs)
        tuning.extend(rows)
        best_all[(R, snr)] = {s: dict(lam=float(v[0]), psnr_val=float(v[1])) for s, v in best.items()}
        for s, (lam, _) in best.items():
            print(f"V3 matched eval R={R} {s} lam={lam:.3g}", flush=True)
            evrows.extend(
                Parallel(n_jobs=n_jobs)(delayed(matched_one)(i, IMG[i], MSK[i], R, snr, lam, s) for i in ev)
            )
    pd.DataFrame(tuning).to_csv(OUT / "V3_matched_tuning.csv", index=False)
    d = pd.DataFrame(evrows)
    d.to_csv(OUT / "V3_matched_solvers.csv", index=False)
    summary = (
        d.groupby(["R", "snr", "solver"], as_index=False)
        .agg(
            n=("slice_index", "count"),
            psnr_mean=("psnr", "mean"),
            psnr_sd=("psnr", "std"),
            ssim_mean=("ssim", "mean"),
            roi_nmse_mean=("roi_nmse", "mean"),
            outer_mean=("outer", "mean"),
            wall_s_mean=("wall_s", "mean"),
        )
        .to_dict("records")
    )
    common.write_json(
        OUT / "V3_matched_summary.json",
        dict(
            status="post hoc / exploratory (v3 design committed before run)",
            design="V3_DESIGN.md",
            best={f"R{R}": v for (R, s), v in best_all.items()},
            summary=summary,
        ),
    )
    print(pd.DataFrame(summary).to_string(index=False))


# ------------------------------------------------------------------ high R
def reconstruct_highR_one(i, x, mask, R, snr, method, params):
    if method == "M0":
        M, y = mo.simulate(x, R, snr, i)
        xh, meta = recon.zero_filled(y, M), dict(matvecs=0, iters=0, converged=True, outer_iters=0)
    elif method == "M1":
        xh, meta = common.reconstruct(x, i, "M1", R, snr, params, tag="V3_highR")
    elif method == "M2":
        xh, meta = common.reconstruct(x, i, "M2", R, snr, params, tag="V3_highR")
    elif method == "WAVELET":
        M, y = mo.simulate(x, R, snr, i)
        xh, meta = wv.fista(y, M, params["lam"], outer=400, rtol=1e-6)
    else:
        raise ValueError(method)
    m = metrics.all_metrics(xh, x, mask)
    return dict(
        slice_index=int(i),
        R=int(R),
        snr=("inf" if not math.isfinite(snr) else float(snr)),
        method=method,
        **m,
        matvecs=int(meta.get("matvecs", 0)),
        outer_iters=int(meta.get("outer_iters", 0)),
        wall_s=float(meta.get("wall_s", np.nan)),
    )


def run_matched_highR(n_jobs: int, quick: bool) -> None:
    """Matched-lambda ADMM/PDHG at R = 12 and 16 (V4 design, D2)."""
    df, splits = _load()
    val = list(splits["recon_val"]["slice_index"])
    ev = list(splits["recon_eval"]["slice_index"])
    if quick:
        val = common.pick_quick(df, val, 4)
        ev = ev[:6]
    snr = config.SNR_PRIMARY
    tuning, evrows, best_all = [], [], {}
    for R in HIGH_R:
        print(f"V4 matched high-R tune R={R} SNR={snr} on {len(val)} val slices", flush=True)
        best, rows = tune_matched_cell(R, snr, val, n_jobs)
        tuning.extend(rows)
        best_all[R] = {s: dict(lam=float(v[0]), psnr_val=float(v[1])) for s, v in best.items()}
        for s, (lam, _) in best.items():
            print(f"V4 matched high-R eval R={R} {s} lam={lam:.3g}", flush=True)
            evrows.extend(
                Parallel(n_jobs=n_jobs)(delayed(matched_one)(i, IMG[i], MSK[i], R, snr, lam, s) for i in ev)
            )
    pd.DataFrame(tuning).to_csv(OUT / "V3_matched_highR_tuning.csv", index=False)
    d = pd.DataFrame(evrows)
    d.to_csv(OUT / "V3_matched_highR_solvers.csv", index=False)
    summary = (
        d.groupby(["R", "snr", "solver"], as_index=False)
        .agg(
            n=("slice_index", "count"),
            psnr_mean=("psnr", "mean"),
            psnr_sd=("psnr", "std"),
            ssim_mean=("ssim", "mean"),
            roi_nmse_mean=("roi_nmse", "mean"),
            outer_mean=("outer", "mean"),
            wall_s_mean=("wall_s", "mean"),
        )
        .to_dict("records")
    )
    common.write_json(
        OUT / "V3_matched_highR_summary.json",
        dict(
            status="exploratory (v4 design committed before run)",
            design="V4_DESIGN.md",
            note="Matched-lambda ADMM/PDHG at R=12/16; extends C4 beyond R<=8.",
            best={f"R{R}": v for R, v in best_all.items()},
            summary=summary,
        ),
    )
    print(pd.DataFrame(summary).to_string(index=False))


def run_highR(n_jobs: int, quick: bool) -> None:
    df, splits = _load()
    ev = list(splits["recon_eval"]["slice_index"])
    if quick:
        ev = ev[:6]
    m2 = load_v3_params()
    wav = json.loads((OUT / "V3_wavelet_summary.json").read_text())["best"]
    rows = []
    for R in ([HIGH_R[0]] if quick else HIGH_R):
        for snr in ([config.SNR_PRIMARY] if quick else config.SNR_LIST):
            for method in ("M0", "M1", "M2", "WAVELET"):
                if method == "M2":
                    k = f"R{R}_SNR{'inf' if not math.isfinite(snr) else int(snr)}"
                    # Use the validation-selected K from the M2* stage when available.
                    sel_path = OUT / "V3_m2star_selection.csv"
                    if sel_path.exists():
                        sel = pd.read_csv(sel_path)
                        sub = sel[(sel.R == R) & sel.selected]
                        sub = sub[pd.to_numeric(sub.snr, errors="coerce") == float(snr)] if math.isfinite(snr) else sub[sub.snr.astype(str) == "inf"]
                        cap = int(sub.K.iloc[0]) if not sub.empty else config.IRLS_OUTER_MAX
                    else:
                        cap = config.IRLS_OUTER_MAX
                    p = dict(m2[(R, snr)])
                    print(f"V3 highR R={R} SNR={snr} M2 K={cap}", flush=True)
                    out = Parallel(n_jobs=n_jobs)(
                        delayed(common.reconstruct)(
                            IMG[i], i, "M2", R, snr, p, settings=_settings(cap), use_cache=True, tag="V3_highR"
                        )
                        for i in ev
                    )
                    for i, (xh, meta) in zip(ev, out):
                        m = metrics.all_metrics(xh, IMG[i], MSK[i])
                        rows.append(dict(slice_index=i, R=R, snr=("inf" if not math.isfinite(snr) else snr), method="M2", **m,
                                         matvecs=meta["matvecs"], outer_iters=meta["outer_iters"], wall_s=meta["wall_s"]))
                    continue
                if method == "M1":
                    p = m1_params_for(R, snr)
                elif method == "WAVELET":
                    k = f"R{R}_SNR{'inf' if not math.isfinite(snr) else int(snr)}"
                    p = dict(lam=float(wav[k]["lam"]))
                else:
                    p = {}
                print(f"V3 highR R={R} SNR={snr} {method}", flush=True)
                rows.extend(
                    Parallel(n_jobs=n_jobs)(
                        delayed(reconstruct_highR_one)(i, IMG[i], MSK[i], R, snr, method, p) for i in ev
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "V3_highR_recon.csv", index=False)
    summary = (
        d.groupby(["R", "snr", "method"], as_index=False)
        .agg(
            n=("slice_index", "count"),
            psnr_mean=("psnr", "mean"),
            psnr_sd=("psnr", "std"),
            ssim_mean=("ssim", "mean"),
            roi_nmse_mean=("roi_nmse", "mean"),
            matvecs_mean=("matvecs", "mean"),
        )
        .to_dict("records")
    )
    common.write_json(
        OUT / "V3_highR_summary.json",
        dict(status="exploratory (v3 design committed before run)", design="V3_DESIGN.md", summary=summary),
    )
    print(pd.DataFrame(summary).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["m2tune", "wavelet", "m2star", "matched", "matchedHighR", "highR", "all"], required=True)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    config.ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.stage in ("m2tune", "all"):
        tune_m2_v3(a.n_jobs, a.quick)
    if a.stage in ("wavelet", "all"):
        run_wavelet(a.n_jobs, a.quick)
    if a.stage in ("m2star", "all"):
        run_m2star(a.n_jobs, a.quick)
    if a.stage in ("matched", "all"):
        run_matched(a.n_jobs, a.quick)
    if a.stage in ("matchedHighR", "all"):
        run_matched_highR(a.n_jobs, a.quick)
    if a.stage in ("highR", "all"):
        run_highR(a.n_jobs, a.quick)
    print(f"V3 recon stage={a.stage} done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
