"""D1b: per-slice early-stopping distribution for the M2 budget check.

POST HOC / EXPLORATORY.  D1 reported the mean PSNR change from a 150-outer-
iteration M2 solve, but a mean of -0.04 dB can hide a few slices that lose
about 1 dB.  This add-on re-solves the 25 dB cells with iterates stored and
records, for every slice, the outer iteration of maximum PSNR, the loss from
that peak to the 150-iteration endpoint, and the final change against the
committed 30-iteration result.

Outputs:
  results/followup/D1_peak_iteration.csv
  results/followup/D1_peak_summary.json
"""
from __future__ import annotations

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

INNER_RTOL = 1e-8
INNER_MAXIT = 300
OUTER_MAXIT = 150


def main() -> None:
    out_dir = config.RESULTS_DIR / "followup"
    out_dir.mkdir(parents=True, exist_ok=True)

    df, img, msk, splits = common.load_all()
    hyper = common.load_hyper()
    idxs = list(splits["recon_eval"]["slice_index"])

    d1 = pd.read_csv(out_dir / "D1_converged_m2.csv")
    d1 = d1[np.isclose(d1.snr, config.SNR_PRIMARY)]

    rows = []
    for R in config.R_LIST:
        p = common.params_for(hyper, "M2", R, config.SNR_PRIMARY)
        for i in idxs:
            x, mask = img[i], msk[i]
            M, y = mo.simulate(x, R, config.SNR_PRIMARY, i)
            _xh, info = rc.tv_irls_cg(
                y,
                M,
                p["lam"],
                p["mu"],
                inner_rtol=INNER_RTOL,
                inner_maxit=INNER_MAXIT,
                outer_tol=1e-10,
                outer_maxit=OUTER_MAXIT,
                store_iterates=True,
            )
            psnr = np.array([metrics.psnr(xk, x) for xk in info["iterates"]])
            peak_iter = int(np.argmax(psnr))
            rows.append(
                dict(
                    slice_index=int(i),
                    R=int(R),
                    snr=float(config.SNR_PRIMARY),
                    peak_iter=peak_iter,
                    peak_psnr=float(psnr[peak_iter]),
                    final_psnr=float(psnr[-1]),
                    peak_to_final_drop=float(psnr[peak_iter] - psnr[-1]),
                )
            )
        print(f"R={R} done", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "D1_peak_iteration.csv", index=False)

    merged = out.merge(
        d1[["slice_index", "R", "d_psnr"]],
        on=["slice_index", "R"],
        how="left",
    )
    summary = []
    for R, g in merged.groupby("R"):
        summary.append(
            dict(
                R=int(R),
                snr=float(config.SNR_PRIMARY),
                n=len(g),
                d_psnr_median=float(g.d_psnr.median()),
                d_psnr_min=float(g.d_psnr.min()),
                d_psnr_max=float(g.d_psnr.max()),
                d_psnr_p05=float(g.d_psnr.quantile(0.05)),
                peak_iter_median=float(g.peak_iter.median()),
                peak_iter_p90=float(g.peak_iter.quantile(0.90)),
                frac_peak_before_30=float((g.peak_iter < config.IRLS_OUTER_MAX).mean()),
                frac_peak_at_or_before_2=float((g.peak_iter <= 2).mean()),
                frac_peak_to_final_drop_gt_0_5db=float((g.peak_to_final_drop > 0.5).mean()),
                peak_to_final_drop_max=float(g.peak_to_final_drop.max()),
            )
        )

    (out_dir / "D1_peak_summary.json").write_text(
        json.dumps(
            dict(
                status="post hoc / exploratory",
                settings=dict(inner_rtol=INNER_RTOL, inner_maxit=INNER_MAXIT, outer_maxit=OUTER_MAXIT),
                summary=summary,
            ),
            indent=1,
        )
    )
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
