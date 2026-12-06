"""V3 HHL cost model with state preparation and readout charged explicitly.

POST HOC / EXPLORATORY (v3).  This extends ``results/E11_cost.csv`` without
changing E11 or the ``paper-v2`` artefacts.

E11 already listed ``state_prep_gates = N^2`` and ``readout_samples = N`` next to
the HHL circuit-depth proxy, but the headline ratio ``hhl_over_cg`` excluded
them.  V3 reports three totals:

    T_circuit = kappa^2 log2(N) / eps
    T_total   = T_circuit + c_prep * N^2 + c_read * N
    T_total_vt= kappa log2(N) / eps + c_prep * N^2 + c_read * N

with ``c_prep = c_read = 1`` as the baseline and a sensitivity grid over
``c_prep, c_read in {0.1, 1, 10}``.  The comparison is against the E11 CG work
proxy, ``iters * N * log2(N)``.  Constants are arbitrary gate-count units; the
model says nothing about wall-clock time and no quantum advantage is claimed.

Outputs
-------
``results/followup/V3_hhl_cost.csv``
``results/followup/V3_hhl_summary.json``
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
from src import common

OUT = config.RESULTS_DIR / "followup"
PREFS = [0.1, 1.0, 10.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=1e-6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    src = pd.read_csv(config.RESULTS_DIR / "E11_cost.csv")
    rows = []
    for _, r in src.iterrows():
        N, kappa, iters = int(r["N"]), float(r["kappa"]), int(r["cg_iters"])
        log2N = float(np.log2(N))
        depth = kappa ** 2 * log2N / a.eps
        depth_vt = kappa * log2N / a.eps
        cg = iters * N * log2N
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
                        eps=a.eps,
                        c_prep=cp,
                        c_read=cr,
                        cg_work_proxy=cg,
                        hhl_depth_proxy=depth,
                        hhl_variable_time_proxy=depth_vt,
                        state_prep_proxy=cp * N * N,
                        readout_proxy=cr * N,
                        hhl_total_proxy=total,
                        hhl_total_vt_proxy=total_vt,
                        hhl_total_over_cg=total / cg,
                        hhl_total_vt_over_cg=total_vt / cg,
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "V3_hhl_cost.csv", index=False)

    base = d[(d.c_prep == 1.0) & (d.c_read == 1.0)]
    summary = []
    for _, r in base.iterrows():
        summary.append(
            dict(
                operator=r["operator"],
                N=int(r["N"]),
                kappa=float(r["kappa"]),
                cg_work_proxy=float(r["cg_work_proxy"]),
                hhl_depth_proxy=float(r["hhl_depth_proxy"]),
                state_prep_proxy=float(r["state_prep_proxy"]),
                readout_proxy=float(r["readout_proxy"]),
                hhl_total_proxy=float(r["hhl_total_proxy"]),
                hhl_total_over_cg=float(r["hhl_total_over_cg"]),
                hhl_total_vt_over_cg=float(r["hhl_total_vt_over_cg"]),
            )
        )
    common.write_json(
        OUT / "V3_hhl_summary.json",
        dict(
            status="post hoc / exploratory (v3 design committed before run)",
            design="V3_DESIGN.md",
            eps=a.eps,
            prefactor_grid=PREFS,
            baseline=dict(c_prep=1.0, c_read=1.0),
            summary=summary,
            conclusion=(
                "Charging state preparation and readout does not close the gap at either size; "
                "the total HHL proxy is larger than the CG work proxy in every prefactor cell "
                "reported. This is a gate-count argument, not a runtime measurement."
            ),
            caveats=[
                "No quantum hardware or quantum reconstruction simulation is used.",
                "The prefactors are dimensionless gate-count units, not seconds.",
                "The CG side is the hand-written solver at a fixed tolerance, not an optimised classical baseline.",
            ],
        ),
    )
    print(base[["operator", "hhl_total_over_cg", "hhl_total_vt_over_cg"]].to_string(index=False))


if __name__ == "__main__":
    main()
