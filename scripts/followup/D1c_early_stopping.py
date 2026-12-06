"""D1c: M2 fidelity and cost when the IRLS outer loop is stopped at 3 or 5.

POST HOC / EXPLORATORY.  D1b showed that every evaluation slice peaks within
the first few outer iterations and that the 30-iteration endpoint is past the
peak.  This script measures what a shorter, early-stopped M2 would deliver:
PSNR, SSIM, ROI-NMSE and matvecs at outer caps 3 and 5, against the frozen
30-iteration result, for R = 2, 4, 6, 8 at 25 dB on all 79 evaluation slices.

Outputs:
  results/followup/D1c_early_stopping.csv
  results/followup/D1c_summary.json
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

CAPS = (3, 5, config.IRLS_OUTER_MAX)


def settings_for(cap):
    return dict(
        inner_rtol=config.CG_RTOL,
        inner_maxit=config.CG_MAXIT,
        outer_tol=config.IRLS_OUTER_TOL,
        outer_maxit=cap,
    )


def run_one(i, R, cap):
    x = IMG[i]
    xh, meta = common.reconstruct(
        x, i, "M2", R, config.SNR_PRIMARY, PARAMS[R], settings=settings_for(cap), use_cache=True
    )
    m = metrics.all_metrics(xh, x, MSK[i])
    return dict(
        slice_index=int(i),
        R=int(R),
        snr=config.SNR_PRIMARY,
        outer_cap=int(cap),
        psnr=m["psnr"],
        ssim=m["ssim"],
        roi_nmse=m["roi_nmse"],
        matvecs=int(meta["matvecs"]),
        outer_iters=int(meta["outer_iters"]),
        wall_s=float(meta["wall_s"]),
        converged=bool(meta["converged"]),
    )


def main() -> None:
    global IMG, MSK, PARAMS
    out_dir = config.RESULTS_DIR / "followup"
    out_dir.mkdir(parents=True, exist_ok=True)

    df, IMG, MSK, splits = common.load_all()
    hyper = common.load_hyper()
    Rs = [int(r) for r in config.R_LIST]
    PARAMS = {R: common.params_for(hyper, "M2", R, config.SNR_PRIMARY) for R in Rs}
    idxs = [int(i) for i in splits["recon_eval"]["slice_index"]]

    jobs = [(i, R, cap) for R in Rs for cap in CAPS for i in idxs]
    out = Parallel(n_jobs=8)(delayed(run_one)(i, R, cap) for i, R, cap in jobs)
    rows = pd.DataFrame(out)
    rows.to_csv(out_dir / "D1c_early_stopping.csv", index=False)

    summary = (
        rows.groupby(["R", "outer_cap"], as_index=False)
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
        .sort_values(["R", "outer_cap"])
    )

    for R in Rs:
        base = summary[(summary.R == R) & (summary.outer_cap == config.IRLS_OUTER_MAX)].iloc[0]
        for cap in (3, 5):
            sub = summary[(summary.R == R) & (summary.outer_cap == cap)]
            if sub.empty:
                continue
            idx = sub.index[0]
            summary.loc[idx, "d_psnr_vs_frozen"] = float(sub.psnr_mean.iloc[0] - base.psnr_mean)
            summary.loc[idx, "d_ssim_vs_frozen"] = float(sub.ssim_mean.iloc[0] - base.ssim_mean)
            summary.loc[idx, "d_roi_nmse_vs_frozen"] = float(sub.roi_nmse_mean.iloc[0] - base.roi_nmse_mean)
            summary.loc[idx, "matvec_ratio_vs_frozen"] = float(sub.matvecs_mean.iloc[0] / base.matvecs_mean)

    # Per-slice paired differences at R=4.
    paired = []
    for cap in (3, 5):
        a = rows[(rows.R == 4) & (rows.outer_cap == cap)].set_index("slice_index")
        b = rows[(rows.R == 4) & (rows.outer_cap == config.IRLS_OUTER_MAX)].set_index("slice_index")
        idx = a.index.intersection(b.index)
        paired.append(
            dict(
                R=4,
                outer_cap=cap,
                n=len(idx),
                d_psnr_median=float(np.median(a.loc[idx, "psnr"] - b.loc[idx, "psnr"])),
                d_psnr_min=float((a.loc[idx, "psnr"] - b.loc[idx, "psnr"]).min()),
                d_psnr_max=float((a.loc[idx, "psnr"] - b.loc[idx, "psnr"]).max()),
                d_ssim_median=float(np.median(a.loc[idx, "ssim"] - b.loc[idx, "ssim"])),
            )
        )

    (out_dir / "D1c_summary.json").write_text(
        json.dumps(
            dict(
                status="post hoc / exploratory",
                description="M2 stopped at 3 or 5 outer IRLS iterations versus the frozen 30-iteration cap",
                R_list=Rs,
                snr=config.SNR_PRIMARY,
                n_eval=len(idxs),
                caps=list(CAPS),
                summary=summary.round(6).to_dict("records"),
                paired_R4=paired,
            ),
            indent=1,
        )
    )
    print(summary.round(3).to_string(index=False))
    print(json.dumps(paired, indent=1))


if __name__ == "__main__":
    main()
