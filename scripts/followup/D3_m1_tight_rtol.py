"""D3: does M1 depend on the loose CG tolerance?

POST HOC / EXPLORATORY.  The committed M1 solve uses ``rtol = 1e-6`` and at most
200 iterations.  In several cells the tuned lambda is tiny and M1 needs only a
couple of matvecs, so it collapses to the zero-filled image.  This script
re-solves M1 with ``rtol = 1e-10`` and a larger iteration cap, and reports the
PSNR/SSIM change, the extra matvecs, and the relative residual and relative
image error.  The residual/error pair distinguishes a genuine optimum from a
stopping-criterion artefact (small residual but large error, or vice versa).

Outputs:
  results/followup/D3_m1_tight_rtol.csv
  results/followup/D3_summary.json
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


def rel_resid(info: dict) -> float:
    r = info.get("resnorms") or [np.nan]
    return float(r[-1] / r[0]) if len(r) and r[0] else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tight-rtol", type=float, default=1e-10)
    ap.add_argument("--tight-maxit", type=int, default=5000)
    a = ap.parse_args()

    out_dir = config.RESULTS_DIR / "followup"
    out_dir.mkdir(parents=True, exist_ok=True)

    df, img, msk, splits = common.load_all()
    hyper = common.load_hyper()
    idxs = list(splits["recon_eval"]["slice_index"])
    if a.quick:
        idxs = common.pick_quick(df, idxs, 8)

    capped = pd.read_csv(config.RESULTS_DIR / "e1_metrics.csv")
    capped = capped[capped.method == "M1"][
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
                p = common.params_for(hyper, "M1", R, snr)
                M, y = mo.simulate(x, R, snr, i)
                x_loose, info_loose = rc.tikhonov_cg(
                    y, M, p["lam"], rtol=config.CG_RTOL, maxit=config.CG_MAXIT
                )
                x_tight, info_tight = rc.tikhonov_cg(
                    y, M, p["lam"], rtol=a.tight_rtol, maxit=a.tight_maxit
                )
                m_loose = metrics.all_metrics(x_loose, x, mask)
                m_tight = metrics.all_metrics(x_tight, x, mask)
                rows.append(
                    dict(
                        slice_index=int(i),
                        R=int(R),
                        snr=float(snr),
                        lam=float(p["lam"]),
                        psnr_loose=m_loose["psnr"],
                        psnr_tight=m_tight["psnr"],
                        d_psnr=m_tight["psnr"] - m_loose["psnr"],
                        ssim_loose=m_loose["ssim"],
                        ssim_tight=m_tight["ssim"],
                        roi_nmse_loose=m_loose["roi_nmse"],
                        roi_nmse_tight=m_tight["roi_nmse"],
                        iters_loose=info_loose["iters"],
                        iters_tight=info_tight["iters"],
                        matvecs_loose=info_loose["matvecs"],
                        matvecs_tight=info_tight["matvecs"],
                        resid_rel_loose=rel_resid(info_loose),
                        resid_rel_tight=rel_resid(info_tight),
                        err_rel_loose=float(np.linalg.norm(x_loose - x) / np.linalg.norm(x)),
                        err_rel_tight=float(np.linalg.norm(x_tight - x) / np.linalg.norm(x)),
                        converged_loose=info_loose["converged"],
                        converged_tight=info_tight["converged"],
                    )
                )

    per_slice = pd.DataFrame(rows)
    per_slice = per_slice.merge(capped, on=["slice_index", "R", "snr"], how="left")
    per_slice["d_psnr_capped"] = per_slice.psnr_tight - per_slice.psnr_capped
    per_slice.to_csv(out_dir / "D3_m1_tight_rtol.csv", index=False)

    summary = (
        per_slice.groupby(["R", "snr"], as_index=False)
        .agg(
            n=("slice_index", "count"),
            psnr_loose=("psnr_loose", "mean"),
            psnr_tight=("psnr_tight", "mean"),
            psnr_capped=("psnr_capped", "mean"),
            d_psnr=("d_psnr", "mean"),
            d_psnr_capped=("d_psnr_capped", "mean"),
            iters_loose=("iters_loose", "mean"),
            iters_tight=("iters_tight", "mean"),
            matvecs_loose=("matvecs_loose", "mean"),
            matvecs_tight=("matvecs_tight", "mean"),
            resid_rel_loose=("resid_rel_loose", "mean"),
            resid_rel_tight=("resid_rel_tight", "mean"),
            err_rel_loose=("err_rel_loose", "mean"),
            err_rel_tight=("err_rel_tight", "mean"),
            tight_converged_rate=("converged_tight", "mean"),
        )
        .to_dict("records")
    )
    (out_dir / "D3_summary.json").write_text(
        json.dumps(dict(status="post hoc / exploratory", params=vars(a), summary=summary), indent=1)
    )
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
