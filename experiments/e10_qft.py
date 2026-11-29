"""E10: gate-level QFT, amplitude encoding and postselection.

Everything here is an exact classical statevector calculation in NumPy; the
"quantum" part is the gate decomposition of the transform, not a hardware run.
Three questions, all answered from the same committed data:

1. **Verification.** Does the hand-written H/controlled-phase/swap circuit equal
   the two-axis 128x128 QFT, and does that equal ``numpy.fft.fft2(x,
   norm="ortho")``?  The convention is ``QFT|j> = N^{-1/2} sum_k
   exp(+2 pi i j k / N)|k>``, so ``QFT^dagger`` is numpy's ``fft`` and the 2-D
   transform on an image is ``QFT^dagger (x) QFT^dagger``.
2. **Postselection.** The masked state is ``|psi> = A|x> / ||A x||`` with
   success probability ``||A x||^2 / ||x||^2``.  We report that probability
   against ``R`` for the actual masks used in E1--E5.  It is the cost side of
   the QFT route: a variable-density mask that keeps a ``1/R`` fraction of the
   k-space *pixels* keeps a larger fraction of the *energy*.
3. **Shots (optional, ``--shots``).** A projective measurement of the
   postselected state gives multinomial counts over retained frequencies.  We
   estimate amplitudes from those counts and report zero-filled PSNR against the
   number of shots.  Phases are taken from the exact state (an oracle
   assumption) and the overall norm is assumed known, so the curve isolates
   per-frequency shot noise only; it is not an end-to-end quantum
   reconstruction.

Caveats recorded in the output: preparing an arbitrary 128x128 image by
amplitude encoding needs O(N^2) gates or QRAM and is not counted; the
k-space oracle and the phase readout are not implemented; the classical
``fft2`` is the reference, not a competitor.

Outputs
-------
``results/E10_qft.json``        verification, postselection summary, caveats
``results/E10_postselect.csv``  per-slice postselection probabilities
``results/E10_shots.csv``       per-slice PSNR vs shots (``--shots`` only)
"""
from __future__ import annotations

import argparse
import datetime
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src import common
from src.quantum.qft import (
    postselection_probability,
    qft2,
    qft2_gate_count,
    qft_gate_count,
)

RESULTS = config.RESULTS_DIR
R_LIST = [2, 4, 6, 8]
SHOT_COUNTS = [1_000, 10_000, 100_000, 1_000_000]
SHOT_DRAWS = 5
SEED_KEY = 2026


# --------------------------------------------------------------------- verification


def verify_transform(n_side: int = 128) -> dict:
    """Gate circuit vs explicit matrix (small n) and vs numpy fft2 (2-D)."""
    from src.quantum.qft import apply_qft, qft_matrix

    rows = []
    for n in (1, 2, 3, 4, 5, 6, 7):
        out = apply_qft(np.eye(2 ** n, dtype=np.complex128), n)
        rows.append(dict(check=f"qft_matrix_n{n}", n_qubits=n, dim=2 ** n,
                         max_abs_error=float(np.abs(out - qft_matrix(n)).max())))
        psi = np.random.default_rng(n).normal(size=(4, 2 ** n)) + 0j
        psi /= np.linalg.norm(psi, axis=1, keepdims=True)
        rt = apply_qft(apply_qft(psi, n), n, inverse=True)
        rows.append(dict(check=f"inverse_roundtrip_n{n}", n_qubits=n, dim=2 ** n,
                         max_abs_error=float(np.abs(rt - psi).max())))

    rng = np.random.default_rng(SEED_KEY)
    for side in (8, 16, 128):
        x = rng.normal(size=(1, side, side))
        err = float(np.abs(qft2(x, inverse=True) - np.fft.fft2(x, norm="ortho")).max())
        rows.append(dict(check=f"fft2_agreement_{side}x{side}", n_qubits=int(np.log2(side)),
                         dim=side * side, max_abs_error=err))
        back = qft2(qft2(x, inverse=True), inverse=False)
        rows.append(dict(check=f"fft2_roundtrip_{side}x{side}", n_qubits=int(np.log2(side)),
                         dim=side * side, max_abs_error=float(np.abs(back - x).max())))

    table = pd.DataFrame(rows)
    return dict(
        convention="QFT|j> = N^-1/2 sum_k exp(+2*pi*i*j*k/N)|k>; QFT^dagger = numpy.fft.fft(norm='ortho'); "
                   "2-D image transform = QFT^dagger (x) QFT^dagger = numpy.fft.fft2(norm='ortho')",
        gate_counts=dict(one_axis_7q=qft_gate_count(7), two_axis_14q=qft2_gate_count(n_side),
                         formula="n + n(n-1)/2 + n//2 per axis, doubled for the separable 2-D transform"),
        max_abs_error_overall=float(table.max_abs_error.max()),
        max_abs_error_fft2=float(table[table.check.str.startswith("fft2_agreement")].max_abs_error.max()),
        rows=rows,
        tolerance="1e-10 absolute on statevector/image entries; observed errors are ~1e-15",
    )


# ------------------------------------------------------------------- postselection


def postselect_table(pool: list[int], img: np.ndarray) -> pd.DataFrame:
    rows = []
    for R in R_LIST:
        for i in pool:
            from src.mri_ops import make_mask

            M = make_mask(img.shape[1], R, (R, int(i)))
            p = postselection_probability(img[i], M)
            rows.append(dict(slice_index=int(i), R=R, sampled_fraction=float(M.mean()),
                             postselection_probability=p))
    return pd.DataFrame(rows)


def summarise_postselect(df: pd.DataFrame, pids: dict[int, str]) -> list[dict]:
    out = []
    for R, g in df.groupby("R"):
        out.append(dict(
            R=int(R), n_slices=int(len(g)),
            sampled_fraction_mean=float(g.sampled_fraction.mean()),
            success_prob_mean=float(g.postselection_probability.mean()),
            success_prob_sd=float(g.postselection_probability.std(ddof=1)),
            success_prob_min=float(g.postselection_probability.min()),
            success_prob_max=float(g.postselection_probability.max()),
            nominal_1_over_R=1.0 / int(R)))
    return out


# ---------------------------------------------------------------------------- shots


def shot_psnr(x: np.ndarray, mask: np.ndarray, S: int, rng: np.random.Generator) -> float:
    """Zero-filled PSNR from S projective measurements of the postselected state.

    Phases and the image norm are assumed known (oracle); only the per-frequency
    magnitudes are estimated from multinomial counts.
    """
    k = np.fft.fft2(x, norm="ortho")
    a = k[mask > 0]
    p = np.abs(a) ** 2
    p = p / p.sum()
    counts = rng.multinomial(S, p)
    phase = np.exp(1j * np.angle(a))
    amp = np.sqrt(counts / S) * phase
    est = np.zeros_like(k)
    est[mask > 0] = amp
    x_hat = np.real(np.fft.ifft2(est, norm="ortho")) * np.linalg.norm(x)
    mse = float(np.mean((x_hat - x) ** 2))
    return float("inf") if mse == 0.0 else float(10.0 * np.log10(1.0 / mse))


def shot_table(pool: list[int], img: np.ndarray) -> pd.DataFrame:
    from src.mri_ops import make_mask

    rows = []
    for R in (4,):
        for i in pool:
            M = make_mask(img.shape[1], R, (R, int(i)))
            for S in SHOT_COUNTS:
                for draw in range(SHOT_DRAWS):
                    rng = np.random.default_rng(np.random.SeedSequence([SEED_KEY, 101, R, int(i), S, draw]))
                    rows.append(dict(slice_index=int(i), R=R, S=S, draw=draw,
                                     psnr=shot_psnr(img[i], M, S, rng)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shots", action="store_true", help="also run the E10b PSNR-vs-shots toy")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N slices only")
    a = ap.parse_args()

    t0 = time.time()
    folds = json.loads((RESULTS / "folds.json").read_text())
    pool = [int(i) for i in folds["slice_index"]]
    df, img, msk, _ = common.load_all()
    if a.limit:
        pool = pool[: a.limit]
    pids = df.set_index("index").pid.to_dict()

    print("verifying the gate-level QFT ...", flush=True)
    verify = verify_transform()
    print(f"  max |circuit - fft2| = {verify['max_abs_error_fft2']:.2e} "
          f"(overall {verify['max_abs_error_overall']:.2e})", flush=True)

    print(f"postselection over {len(pool)} slices ...", flush=True)
    ps = postselect_table(pool, img)
    ps["pid"] = ps.slice_index.map(pids)
    ps.to_csv(RESULTS / "E10_postselect.csv", index=False)
    ps_summary = summarise_postselect(ps, pids)
    for row in ps_summary:
        print(f"  R={row['R']}: success {row['success_prob_mean']:.3f} "
              f"(1/R = {row['nominal_1_over_R']:.3f})", flush=True)

    doc = dict(
        experiment="E10", written_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        n_slices=len(pool), n_patients=int(ps.pid.nunique()),
        verification=verify, postselection=ps_summary,
        postselection_note="success probability is energy-weighted, so it exceeds the 1/R pixel fraction "
                           "because the variable-density mask keeps the low-frequency centre",
        caveats=[
            "All numbers are exact classical statevector arithmetic; no quantum hardware is used and no speedup is claimed.",
            "Amplitude-encoding an arbitrary 128x128 image needs O(N^2) gates or QRAM; that cost is not counted.",
            "The k-space oracle, the postselection measurement and the phase readout are assumed, not implemented.",
            "The classical fft2 is the correctness reference, not a performance competitor.",
        ],
    )
    if a.shots:
        print("E10b: PSNR vs shots ...", flush=True)
        shots = shot_table(pool, img)
        shots.to_csv(RESULTS / "E10_shots.csv", index=False)
        summ = (shots.groupby(["R", "S"]).psnr.agg(["mean", "std", "min", "max"])
                .reset_index().to_dict("records"))
        doc["shots"] = dict(n_slices=len(pool), draws_per_slice=SHOT_DRAWS, counts=SHOT_COUNTS,
                            summary=summ,
                            model="multinomial counts over retained frequencies; phases and image norm "
                                  "taken from the exact state (oracle); zero-filled inverse QFT; PSNR(MAX=1)")
    common.write_json(RESULTS / "E10_qft.json", doc)
    print(f"E10 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
