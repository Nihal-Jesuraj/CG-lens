"""E11: what would HHL cost here?  A cost model plus a 4x4 verification toy.

This is an **analysis**, not a benchmark and not a reconstruction method.  No
quantum hardware is used, no speedup is claimed, and nothing here changes E1--E5
or E8.

The comparison is between

* CG on the hand-written Tikhonov system, whose measured cost is
  ``iters * O(N log N)`` matvecs (``N`` unknowns, ``iters ~ sqrt(kappa)``), and
* HHL, whose circuit depth is ``O(kappa^2 log N / eps)`` (or ``O(kappa log N)``
  with variable-time amplitude amplification), *plus* the cost nobody counts in
  the asymptotic statement: state preparation for an arbitrary image
  (``O(N^2)`` gates or QRAM) and readout of a classical image
  (``O(N^2)`` amplitudes by tomography).

Numbers come from committed files only: ``results/e2a1_summary.csv`` (32x32
kappa and CG iterations) and ``results/e2a2_cg.csv`` (128x128 ``kappa_est`` and
the iteration at which the residual crosses ``1e-9``).

The toy is a seven-qubit exact statevector HHL on a 4x4 system; it exists to
confirm that the gate-count model corresponds to a circuit that really inverts a
small system, and to show the clock-resolution error shrinking with the clock
register.  See :mod:`src.quantum.hhl`.

Outputs
-------
``results/E11_hhl.json``  cost model, ratios, toy table, caveats
``results/E11_cost.csv``  the cost table in long form
"""
from __future__ import annotations

import argparse
import datetime
import json
import time

import numpy as np
import pandas as pd

import config
from src import common
from src.quantum.hhl import hhl_solve

RESULTS = config.RESULTS_DIR
SEED_KEY = 2026
TOL = 1e-9


def cg_rows() -> list[dict]:
    rows = []
    a1 = pd.read_csv(RESULTS / "e2a1_summary.csv")
    for _, r in a1.iterrows():
        N = 32 * 32
        rows.append(dict(operator="32x32", N=N, n_qubits=int(np.log2(N)),
                         mu=float(r["mu"]), lam=float(r["lam"]),
                         kappa=float(r["kappa"]), cg_iters=int(r["iters"]),
                         source="results/e2a1_summary.csv"))
    a2 = pd.read_csv(RESULTS / "e2a2_cg.csv")
    kappa = float(a2["kappa_est"].iloc[0])
    iters = int(a2.loc[a2["resid_rel"] < TOL, "k"].min())
    rows.append(dict(operator="128x128", N=128 * 128, n_qubits=14,
                     mu=float("nan"), lam=float("nan"),
                     kappa=kappa, cg_iters=iters,
                     source="results/e2a2_cg.csv (first k with resid_rel < 1e-9)"))
    return rows


def cost_table(rows: list[dict], eps: float = 1e-6) -> pd.DataFrame:
    """Add the HHL circuit-depth proxy and the readout/preparation costs."""
    out = []
    for r in rows:
        N, kappa, iters = r["N"], r["kappa"], r["cg_iters"]
        log2N = np.log2(N)
        hhl_depth = kappa ** 2 * log2N / eps          # O(kappa^2 log N / eps)
        hhl_vt = kappa * log2N / eps                  # variable-time variant
        cg_work = iters * N * log2N                   # sparse matvec cost
        out.append({**r, "eps": eps,
                    "cg_work_proxy": cg_work,
                    "hhl_depth_proxy": hhl_depth,
                    "hhl_variable_time_proxy": hhl_vt,
                    "hhl_over_cg": hhl_depth / cg_work,
                    "state_prep_gates": N * N,       # amplitude encoding, worst case
                    "readout_samples": N})           # one sample per amplitude
    return pd.DataFrame(out)


def toy_table() -> list[dict]:
    rng = np.random.default_rng(SEED_KEY)
    lam = np.array([0.25, 0.4375, 0.625, 0.8125])   # exact multiples of 1/16
    Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    A_exact = Q @ np.diag(lam) @ Q.T
    b = rng.normal(size=4)

    L = np.array([[1.0, -1.0, 0.0, 0.0], [-1.0, 2.0, -1.0, 0.0],
                  [0.0, -1.0, 2.0, -1.0], [0.0, 0.0, -1.0, 1.0]])
    A_gen = L + 0.5 * np.eye(4)
    A_gen = A_gen / (np.linalg.eigvalsh(A_gen).max() + 0.2)

    rows = []
    for name, A, clocks in (("exact-spectrum", A_exact, [4]),
                            ("generic", A_gen, [5, 6, 8])):
        for n_c in clocks:
            r = hhl_solve(A, b, n_clock=n_c)
            rows.append(dict(system=name, n_clock=n_c, n_qubits=r["n_qubits"],
                             clock_resolution=r["clock_resolution"],
                             success_probability=r["success_probability"],
                             fidelity_vs_exact=r["fidelity_vs_exact"],
                             relative_error=r["relative_error"],
                             C=r["C"], eigenvalues=r["eigenvalues"],
                             gate_counts=r["gate_counts"]))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eps", type=float, default=1e-6, help="target precision in the cost proxy")
    ap.add_argument("--no-toy", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    rows = cg_rows()
    table = cost_table(rows, eps=a.eps)
    table.to_csv(RESULTS / "E11_cost.csv", index=False)
    print(table[["operator", "kappa", "cg_iters", "hhl_over_cg"]].to_string(index=False), flush=True)

    toy = [] if a.no_toy else toy_table()
    if toy:
        print(pd.DataFrame(toy)[["system", "n_clock", "n_qubits", "fidelity_vs_exact"]]
              .to_string(index=False), flush=True)

    doc = dict(
        experiment="E11",
        written_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        status="analysis only: no quantum advantage is claimed and none is observed",
        eps=a.eps,
        cost_model=dict(
            cg="iters * O(N log N) per matvec; measured iters from the committed files",
            hhl="O(kappa^2 log N / eps) circuit depth (O(kappa log N) with variable-time "
                "amplitude amplification), excluding state preparation and readout",
            omitted="state preparation for an arbitrary image (O(N^2) gates or QRAM) and "
                    "classical readout (O(N^2) amplitudes by tomography) are listed separately "
                    "because they dominate at these sizes",
            note="the proxy is a gate-count model, not a runtime measurement; the two sides are "
                 "not directly commensurable and the ratio is indicative only"),
        rows=table.to_dict("records"),
        toy=toy,
        conclusion="At N = 1024 and 16384 the measured kappa (17.9 to 4019.5) makes the HHL "
                   "depth proxy larger than the CG work proxy, and preparation plus readout add "
                   "at least O(N^2) on the quantum side. On this evidence the quantum route "
                   "offers no advantage for this reconstruction problem; this is a cost-model "
                   "argument, not a demonstration.",
        caveats=[
            "No quantum hardware and no quantum simulation of the reconstruction is used; the toy is 4x4 and classical.",
            "The cost proxy ignores constants and the O(kappa log N) variable-time variant is listed separately.",
            "The comparison is against the hand-written CG with a fixed tolerance, not against an optimised classical solver.",
        ],
    )
    common.write_json(RESULTS / "E11_hhl.json", doc)
    print(f"E11 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
