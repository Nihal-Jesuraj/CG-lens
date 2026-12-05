"""D2: is the M2 upper edge of the mu grid binding?

NOT RUN FOR THE PAPER. The committed M2 grid is ``mu in {1e-2, 1e-3, 1e-4}`` and
``mu = 1e-2`` was selected in every 25 dB cell, so the upper edge was never
tested. This script re-tunes M2 on ``recon_val`` with ``mu = 1e-1`` added and
reports whether the selected mu moves to the new edge and how much PSNR changes.

It does not overwrite ``results/hyperparams.json``.

Output: results/followup/D2_tuning_mu_extended.csv and D2_summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import common
from experiments.tune import tune_cell


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--extra-mu", type=float, default=1e-1)
    a = ap.parse_args()

    out_dir = config.RESULTS_DIR / "followup"
    out_dir.mkdir(parents=True, exist_ok=True)

    df, img, _msk, splits = common.load_all()
    hyper = common.load_hyper()
    idxs = list(splits["recon_val"]["slice_index"])
    if a.quick:
        idxs = common.pick_quick(df, idxs, config.QUICK_SLICES // 2)
    mus = sorted(set(config.M2_MUS) | {a.extra_mu})

    rows, summary = [], []
    for R in config.R_LIST:
        for snr in config.SNR_LIST:
            print(f"D2 tuning M2 R={R} SNR={snr} on {len(idxs)} recon_val slices", flush=True)
            best, cell_rows = tune_cell("M2", R, snr, idxs, img, config.M2_LAMBDAS, mus, a.n_jobs)
            rows.extend(cell_rows)
            committed = hyper["M2"][common.cell_key(R, snr)]
            summary.append(
                dict(
                    R=R,
                    snr=snr if math.isfinite(snr) else "inf",
                    committed_lam=committed["lam"],
                    committed_mu=committed["mu"],
                    committed_psnr=committed["psnr_mean"],
                    extended_lam=best["lam"],
                    extended_mu=best["mu"],
                    extended_psnr=best["psnr_mean"],
                    delta_psnr=best["psnr_mean"] - committed["psnr_mean"],
                    mu_at_upper_edge=best["mu"] == max(mus),
                    n_slices=len(idxs),
                )
            )

    pd.DataFrame(rows).to_csv(out_dir / "D2_tuning_mu_extended.csv", index=False)
    (out_dir / "D2_summary.json").write_text(
        json.dumps(dict(params=vars(a), mu_grid=mus, summary=summary), indent=1)
    )
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
