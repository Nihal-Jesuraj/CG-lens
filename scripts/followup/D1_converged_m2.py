"""D1: how much does the 30-outer-iteration M2 budget cost?

POST HOC / EXPLORATORY. This script re-solves M2 on the reconstruction
evaluation set with a tighter inner tolerance (1e-8) and a 150-outer-iteration
budget (five times the committed cap), then compares PSNR/SSIM/ROI-NMSE against
the capped (30-iteration) committed results for every (R, SNR) cell.  It also
writes a PSNR-versus-outer-iteration curve for one representative slice so the
early-stopping effect is visible.

The committed M2 numbers use ``config.IRLS_OUTER_MAX = 30``; this script
quantifies the gap without changing any committed table or
``results/hyperparams.json``.

Outputs:
  results/followup/D1_converged_m2.csv
  results/followup/D1_psnr_curve.csv
  results/followup/D1_summary.json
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
from src import common, metrics
from src import mri_ops as mo
from src import recon as rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test on a few slices (not scientific)")
    ap.add_argument("--outer-maxit", type=int, default=500, help="outer IRLS budget")
    ap.add_argument("--inner-rtol", type=float, default=1e-10)
    ap.add_argument("--inner-maxit", type=int, default=None)
    ap.add_argument("--no-curve", action="store_true", help="skip the PSNR-vs-iteration curve")
    a = ap.parse_args()

    out_dir = config.RESULTS_DIR / "followup"
    out_dir.mkdir(parents=True, exist_ok=True)

    df, img, msk, splits = common.load_all()
    hyper = common.load_hyper()
    idxs = list(splits["recon_eval"]["slice_index"])
    if a.quick:
        idxs = common.pick_quick(df, idxs, 8)
    inner_maxit = a.inner_maxit or max(config.CG_MAXIT * 5, 1000)

    capped = pd.read_csv(config.RESULTS_DIR / "e1_metrics.csv")
    capped = capped[capped.method == "M2"][
        ["slice_index", "R", "snr", "psnr", "ssim", "roi_nmse", "converged", "matvecs"]
    ].rename(
        columns={
            "psnr": "psnr_capped",
            "ssim": "ssim_capped",
            "roi_nmse": "roi_nmse_capped",
            "converged": "converged_capped",
            "matvecs": "matvecs_capped",
        }
    )

    rows = []
    for i in idxs:
        x, mask = img[i], msk[i]
        for R in config.R_LIST:
            for snr in config.SNR_LIST:
                p = common.params_for(hyper, "M2", R, snr)
                settings = dict(
                    inner_rtol=a.inner_rtol,
                    inner_maxit=inner_maxit,
                    outer_tol=1e-10,
                    outer_maxit=a.outer_maxit,
                )
                xh, info = common.reconstruct(
                    x, i, "M2", R, snr, p, settings=settings, use_cache=False, tag="D1"
                )
                m = metrics.all_metrics(xh, x, mask)
                rows.append(
                    dict(
                        slice_index=int(i),
                        R=int(R),
                        snr=float(snr),
                        lam=float(p["lam"]),
                        mu=float(p["mu"]),
                        converged=bool(info["converged"]),
                        outer_iters=int(info["outer_iters"]),
                        matvecs=int(info["matvecs"]),
                        n_violations=int(info["n_violations"]),
                        **m,
                    )
                )

    per_slice = pd.DataFrame(rows)
    per_slice = per_slice.merge(capped, on=["slice_index", "R", "snr"], how="left")
    per_slice["d_psnr"] = per_slice.psnr - per_slice.psnr_capped
    per_slice["d_ssim"] = per_slice.ssim - per_slice.ssim_capped
    per_slice["d_roi_nmse"] = per_slice.roi_nmse - per_slice.roi_nmse_capped
    per_slice.to_csv(out_dir / "D1_converged_m2.csv", index=False)

    summary = (
        per_slice.groupby(["R", "snr"], as_index=False, dropna=False)
        .agg(
            n=("slice_index", "count"),
            converged_rate=("converged", "mean"),
            psnr_mean=("psnr", "mean"),
            psnr_capped_mean=("psnr_capped", "mean"),
            d_psnr_mean=("d_psnr", "mean"),
            d_psnr_min=("d_psnr", "min"),
            d_psnr_max=("d_psnr", "max"),
            ssim_mean=("ssim", "mean"),
            ssim_capped_mean=("ssim_capped", "mean"),
            d_ssim_mean=("d_ssim", "mean"),
            roi_nmse_mean=("roi_nmse", "mean"),
            roi_nmse_capped_mean=("roi_nmse_capped", "mean"),
            d_roi_nmse_mean=("d_roi_nmse", "mean"),
            outer_iters_mean=("outer_iters", "mean"),
            outer_iters_max=("outer_iters", "max"),
            matvecs_mean=("matvecs", "mean"),
        )
        .to_dict("records")
    )

    curve_rows = []
    if not a.no_curve:
        i = int(idxs[0])
        R, snr = config.R_PRIMARY, config.SNR_PRIMARY
        p = common.params_for(hyper, "M2", R, snr)
        M, y = mo.simulate(img[i], R, snr, i)
        xh, info = rc.tv_irls_cg(
            y,
            M,
            p["lam"],
            p["mu"],
            inner_rtol=a.inner_rtol,
            inner_maxit=inner_maxit,
            outer_tol=1e-10,
            outer_maxit=a.outer_maxit,
            store_iterates=True,
        )
        for k, xk in enumerate(info["iterates"]):
            curve_rows.append(
                dict(
                    slice_index=i,
                    R=R,
                    snr=snr,
                    outer_iter=k,
                    psnr=metrics.psnr(xk, img[i]),
                    ssim=metrics.ssim(xk, img[i]),
                    roi_nmse=metrics.roi_nmse(xk, img[i], msk[i]),
                )
            )
        pd.DataFrame(curve_rows).to_csv(out_dir / "D1_psnr_curve.csv", index=False)

    (out_dir / "D1_summary.json").write_text(
        json.dumps(
            dict(
                status="post hoc / exploratory",
                params=vars(a),
                curve_slice=int(idxs[0]) if curve_rows else None,
                summary=summary,
            ),
            indent=1,
        )
    )
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
