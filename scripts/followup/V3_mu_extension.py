"""V3 mu-grid edge extension (post hoc / exploratory).

The v3 design (``V3_DESIGN.md``, C3) says: re-tune M2 with ``mu = 1e-1``
included, and *extend once more if 1e-1 is still an edge*.  ``D2`` and
``V3_m2_tuning.csv`` show that the selected ``mu`` is ``1e-1`` at R = 2 and
R = 4 with 25 dB noise, so this script evaluates the next half-decade
(``1e-0.5``) and decade (``1e0``) at the already-selected lambda on the same
``recon_val`` slices.

It does not change ``results/hyperparams.json`` or any frozen v2 file.  It
writes ``V3_mu_extension.csv`` and ``V3_mu_extension_summary.json`` so the
"interior optimum" sentence in the paper is reproducible.

Run from the repository root::

    python scripts/followup/V3_mu_extension.py --n-jobs 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import common
from experiments.tune import mean_psnr

OUT = config.RESULTS_DIR / "followup"
MU_EXT = [10 ** -0.5, 10 ** 0.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=1)
    a = ap.parse_args()

    tuning = pd.read_csv(OUT / "V3_m2_tuning.csv")
    edge = tuning[tuning["mu"].round(12) == 1e-1]
    if edge.empty:
        raise SystemExit("no cell selected mu=1e-1; nothing to extend")

    df, IMG, _MSK, splits = common.load_all()
    val = list(splits["recon_val"]["slice_index"])
    rows, summary = [], []
    for _, r in edge.iterrows():
        R, snr, lam = int(r["R"]), float(r["snr"]), float(r["lam"])
        grid = [1e-1, *MU_EXT]
        vals = {}
        for mu in grid:
            v = mean_psnr("M2", R, snr, dict(lam=lam, mu=mu), val, IMG, a.n_jobs)
            vals[mu] = v
            rows.append(dict(R=R, snr=snr, lam=lam, mu=mu, psnr_val=v,
                             n_slices=len(val), is_selected=(mu == 1e-1)))
            print(f"R={R} snr={snr} lam={lam:g} mu={mu:.4g} psnr_val={v:.6f}", flush=True)
        best_mu = max(vals, key=vals.get)
        summary.append(dict(R=R, snr=snr, lam=lam, selected_mu=1e-1,
                            best_mu=best_mu, best_psnr=vals[best_mu],
                            psnr_at_1e_1=vals[1e-1],
                            delta_vs_1e_1=vals[best_mu] - vals[1e-1],
                            extended_psnr={f"{k:.4g}": v for k, v in vals.items()}))

    pd.DataFrame(rows).to_csv(OUT / "V3_mu_extension.csv", index=False)
    common.write_json(OUT / "V3_mu_extension_summary.json", dict(
        status="post hoc / exploratory (v3 design C3 edge rule)",
        design="V3_DESIGN.md",
        rule="evaluate mu in {1e-1, 1e-0.5, 1e0} at the selected lambda on recon_val",
        summary=summary,
    ))
    for s in summary:
        verdict = "interior" if s["best_mu"] == 1e-1 else "moved"
        print(f"R={s['R']} best_mu={s['best_mu']:.4g} "
              f"delta_vs_1e-1={s['delta_vs_1e_1']:+.4f} dB -> {verdict}")


if __name__ == "__main__":
    main()
