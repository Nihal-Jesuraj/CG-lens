"""D7b: tune ADMM/PDHG lambda on recon_val, then rerun the six evaluation slices.

POST HOC / EXPLORATORY.  The original D7 inherited M2's lambda, which was tuned
for the smoothed-TV objective (lambda, mu).  ADMM and Chambolle--Pock solve the
anisotropic-TV objective without mu, so their lambda should be selected on the
same validation slices and grid rather than inherited.  This script:

  1. tunes lambda separately for ADMM and PDHG on all 30 ``recon_val`` slices at
     R=4, 25 dB, using the frozen M2 lambda grid and the same edge-extension
     rule (PSNR selection);
  2. reruns both solvers on the first six ``recon_eval`` slices with the tuned
     lambda, alongside the committed M2 and zero-filled images;
  3. writes the tuning table and the matched-lambda solver table.

The phase/Rician results in D7 are unaffected and are not rerun here.

Outputs:
  results/followup/D7b_lambda_tuning.csv
  results/followup/D7b_solver_reference.csv
  results/followup/D7b_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import common, metrics
from src import mri_ops as mo
from scripts.followup.D7_optional_solvers import admm_tv, chambolle_pock_tv

R, SNR = config.R_PRIMARY, config.SNR_PRIMARY
ADMM_OUTER = 400
PDHG_OUTER = 2500


def solve_one(i, lam, solver):
    x = IMG[i]
    M, y = mo.simulate(x, R, SNR, i)
    if solver == "ADMM":
        xh, info = admm_tv(y, M, lam, outer=ADMM_OUTER)
    else:
        xh, info = chambolle_pock_tv(y, M, lam, outer=PDHG_OUTER)
    return dict(
        slice_index=int(i),
        solver=solver,
        lam=float(lam),
        psnr=metrics.psnr(xh, x),
        ssim=metrics.ssim(xh, x),
        roi_nmse=metrics.roi_nmse(xh, x, MSK[i]),
        outer=int(info["outer"]),
        objective=float(info["objective"]),
    )


def _extend(grid, side):
    lo, hi = min(grid), max(grid)
    return [lo * 10 ** (-0.5 * k) for k in (1, 2)] if side == "low" else [hi * 10 ** (0.5 * k) for k in (1, 2)]


def main() -> None:
    global IMG, MSK
    out_dir = config.RESULTS_DIR / "followup"
    out_dir.mkdir(parents=True, exist_ok=True)

    df, IMG, MSK, splits = common.load_all()
    val = list(splits["recon_val"]["slice_index"])

    rows, evaluated = [], {}
    tried = set()
    grid = list(config.M2_LAMBDAS)
    rounds = 0
    while True:
        grid = sorted(set(grid) - tried)
        if not grid:
            break
        jobs = [(i, lam, s) for s in ("ADMM", "PDHG") for lam in grid for i in val]
        out = Parallel(n_jobs=8)(delayed(solve_one)(i, lam, s) for i, lam, s in jobs)
        for r in out:
            rows.append(dict(r, round=rounds, split="recon_val", n_slices=len(val)))
        d = pd.DataFrame(out)
        ev = d.groupby(["solver", "lam"]).psnr.mean()
        for (s, lam), v in ev.items():
            evaluated[(s, lam)] = float(v)
        tried.update((s, lam) for s in ("ADMM", "PDHG") for lam in grid)
        print(f"round {rounds}: {len(grid)} lambdas x 2 solvers on {len(val)} slices", flush=True)
        # Edge rule, applied independently to each solver.
        new_grid = set()
        done = True
        for s in ("ADMM", "PDHG"):
            sub = {lam: v for (ss, lam), v in evaluated.items() if ss == s}
            best = max(sub, key=sub.get)
            lo, hi = min(sub), max(sub)
            if best == lo:
                new_grid.update(_extend(sorted(sub), "low"))
                done = False
            elif best == hi:
                new_grid.update(_extend(sorted(sub), "high"))
                done = False
        if done or rounds >= config.EDGE_MAX_EXTENSIONS:
            break
        grid = sorted(new_grid)
        rounds += 1

    tune = pd.DataFrame(rows)
    tune.to_csv(out_dir / "D7b_lambda_tuning.csv", index=False)

    best = {}
    for s in ("ADMM", "PDHG"):
        sub = {lam: evaluated[(ss, lam)] for (ss, lam) in evaluated if ss == s}
        lam = max(sub, key=sub.get)
        best[s] = dict(lam=float(lam), psnr_mean=float(sub[lam]))

    # Rerun the six evaluation slices with the tuned lambda.
    evals = list(splits["recon_eval"]["slice_index"])[:6]
    eval_rows = []
    for s in ("ADMM", "PDHG"):
        lam = best[s]["lam"]
        out = Parallel(n_jobs=6)(delayed(solve_one)(i, lam, s) for i in evals)
        for r in out:
            eval_rows.append(dict(r, split="recon_eval", n_slices=len(evals)))

    hyper = common.load_hyper()
    p = common.params_for(hyper, "M2", R, SNR)
    for i in evals:
        x = IMG[i]
        xm, _ = common.reconstruct(x, i, "M2", R, SNR, p, use_cache=True)
        M, y = mo.simulate(x, R, SNR, i)
        x0 = mo.AH(y, M)
        for name, xh in (("M2_committed", xm), ("zero_filled", x0)):
            m = metrics.all_metrics(xh, x, MSK[i])
            eval_rows.append(
                dict(
                    slice_index=int(i),
                    solver=name,
                    lam=float(p["lam"]) if name == "M2_committed" else np.nan,
                    psnr=m["psnr"],
                    ssim=m["ssim"],
                    roi_nmse=m["roi_nmse"],
                    outer=np.nan,
                    objective=np.nan,
                    split="recon_eval",
                    n_slices=len(evals),
                )
            )

    ref = pd.DataFrame(eval_rows)
    ref.to_csv(out_dir / "D7b_solver_reference.csv", index=False)

    summary = (
        ref.groupby("solver", as_index=False)
        .agg(
            n=("slice_index", "count"),
            psnr_mean=("psnr", "mean"),
            psnr_sd=("psnr", "std"),
            ssim_mean=("ssim", "mean"),
            roi_nmse_mean=("roi_nmse", "mean"),
            lam=("lam", "first"),
        )
        .to_dict("records")
    )
    (out_dir / "D7b_summary.json").write_text(
        json.dumps(
            dict(
                status="post hoc / exploratory",
                design="lambda tuned separately for ADMM and PDHG on recon_val, same grid and edge rule as M2",
                R=R,
                snr=SNR,
                n_val=len(val),
                n_eval=len(evals),
                best=best,
                summary=summary,
            ),
            indent=1,
        )
    )
    print(pd.DataFrame(summary).to_string(index=False))
    print("best lambda:", best)


if __name__ == "__main__":
    main()
