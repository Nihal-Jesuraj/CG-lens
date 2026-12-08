"""V3 quantum-kernel diagnostics: stable rank, alignment, geometric difference.

POST HOC / EXPLORATORY (v3).  This does not re-run E9 and does not change the
E9 pre-registration.  It reads the committed E9 diagnostics (spectrum, KTA,
balanced accuracy) and recomputes, on one representative patient-disjoint fold
per level, the quantum and RBF kernels from the *same* q = 8 PCA features and
the E9-tuned hyperparameters, so the two kernels are comparable.

Diagnostics
-----------
* stable rank ``||K||_F^2 / ||K||_2^2`` (near 1 means an almost rank-one kernel);
* kernel-target alignment on the training fold only;
* geometric difference
      d_G(K1, K2) = sqrt(tr(K1^-1 K2) + tr(K2^-1 K1) - 2n)
  with a ridge ``1e-6 * mean(diag)`` for numerical stability.

The geometric difference is descriptive.  A large value means the two kernels
induce different geometries; it is not evidence that either is better.

Outputs
-------
``results/followup/V3_quantum_diagnostics.csv``
``results/followup/V3_quantum_diagnostics.json``
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import common, pca as pcam, svm
from src.quantum import feature_maps as fm, kernels as kn
from experiments.e9_qsvm import (
    apply_map, build_features, load_folds, load_pool,
)

OUT = config.RESULTS_DIR / "followup"
LEVELS = ["original", "M0_R4_SNR25", "M1_R4_SNR25", "M2_R4_SNR25"]


def geom_diff(K1: np.ndarray, K2: np.ndarray, ridge: float = 1e-6) -> float:
    n = K1.shape[0]
    scale = max(float(np.mean(np.diag(K1))), float(np.mean(np.diag(K2))), 1e-12)
    A = K1 + ridge * scale * np.eye(n)
    B = K2 + ridge * scale * np.eye(n)
    val = float(np.trace(np.linalg.solve(A, K2)) + np.trace(np.linalg.solve(B, K1)) - 2 * n)
    return float(np.sqrt(max(val, 0.0)))


def rbf_kernel(Z: np.ndarray, gamma: float) -> np.ndarray:
    d2 = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2)
    return np.exp(-gamma * d2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=None, help="single fold; omit for all 15 fold-runs")
    ap.add_argument("--repeat", type=int, default=None, help="single repeat; omit for all")
    ap.add_argument("--n-jobs", type=int, default=2)
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    pool, folds = load_folds()
    df, img, _msk, sub = load_pool(pool)
    y = sub.y.to_numpy().astype(int)
    pids = sub.pid.astype(str).to_numpy()
    sidx = np.array(pool)
    hyper = common.load_hyper()
    X_by_level = build_features(LEVELS, pool, df, img, hyper, a.n_jobs)
    tuning = json.loads((config.RESULTS_DIR / "E9_tuning.json").read_text())["primary"]
    tmap = {(r["level"], r["repeat"], r["fold"], r["model"]): r for r in tuning}

    if a.repeat is None and a.fold is None:
        runs = [(f["repeat"], f["fold"]) for f in folds]
    else:
        runs = [(0 if a.repeat is None else a.repeat, 0 if a.fold is None else a.fold)]

    rows = []
    for repeat, fold in runs:
      fo = next(f for f in folds if f["repeat"] == repeat and f["fold"] == fold)
      tr, te = np.array(fo["train"]), np.array(fo["test"])
      for level in LEVELS:
          X = X_by_level[level]
          qpar = tmap[(level, repeat, fold, "qsvm")]
          rpar = tmap[(level, repeat, fold, "rbf")]
          q = int(qpar["q"])
          pca = pcam.PCA(n_components=q).fit(X[tr])
          Ztr = pca.transform(X[tr])
          scaler = fm.AngleScaler(qpar["s"]).fit(Ztr)
          Phi = apply_map(scaler.transform(Ztr), qpar["map"], qpar["L"])
          Kq = kn.gram(Phi)
          gamma = svm.gamma_from_g(rpar["g"], Ztr)
          Kr = rbf_kernel(Ztr, gamma)

          rep_q = kn.psd_report(Kq)
          rep_r = kn.psd_report(Kr)
          rows.append(
              dict(
                  level=level,
                  repeat=int(repeat),
                  fold=int(fold),
                  n_train=len(tr),
                  q=q,
                  map=qpar["map"],
                  L=qpar["L"],
                  C_q=float(qpar["C"]),
                  s_q=float(qpar["s"]),
                  C_r=float(rpar["C"]),
                  g_r=float(rpar["g"]),
                  quantum_stable_rank=rep_q["effective_rank"],
                  rbf_stable_rank=rep_r["effective_rank"],
                  quantum_min_eig=rep_q["min_eig"],
                  rbf_min_eig=rep_r["min_eig"],
                  quantum_kta=kn.kernel_target_alignment(Kq, y[tr]),
                  rbf_kta=kn.kernel_target_alignment(Kr, y[tr]),
                  geometric_difference=geom_diff(Kq, Kr),
                  pca_var_retained=float(np.sum(pca.explained_variance_ratio_[:q])),
              )
          )
          print(rows[-1], flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(OUT / "V3_quantum_diagnostics.csv", index=False)

    # Aggregate the committed E9 diagnostics (all 15 folds x 4 levels).
    diag = json.loads((config.RESULTS_DIR / "E9_diagnostics.json").read_text())["primary"]
    dd = pd.DataFrame([{k: v for k, v in r.items() if k != "spectrum"} for r in diag])
    agg = (
        dd.groupby("level", as_index=False)
        .agg(
            n=("balanced_accuracy", "count"),
            effective_rank_mean=("effective_rank", "mean"),
            effective_rank_sd=("effective_rank", "std"),
            kta_mean=("kta", "mean"),
            kta_sd=("kta", "std"),
            ba_mean=("balanced_accuracy", "mean"),
            ba_sd=("balanced_accuracy", "std"),
        )
        .to_dict("records")
    )

    all15 = (
        d.groupby("level", as_index=False)
        .agg(
            n=("fold", "count"),
            n_folds=("fold", "nunique"),
            n_repeats=("repeat", "nunique"),
            quantum_stable_rank_mean=("quantum_stable_rank", "mean"),
            quantum_stable_rank_sd=("quantum_stable_rank", "std"),
            rbf_stable_rank_mean=("rbf_stable_rank", "mean"),
            rbf_stable_rank_sd=("rbf_stable_rank", "std"),
            quantum_kta_mean=("quantum_kta", "mean"),
            quantum_kta_sd=("quantum_kta", "std"),
            rbf_kta_mean=("rbf_kta", "mean"),
            rbf_kta_sd=("rbf_kta", "std"),
            geometric_difference_mean=("geometric_difference", "mean"),
            geometric_difference_sd=("geometric_difference", "std"),
        )
        .to_dict("records")
    )
    common.write_json(
        OUT / "V3_quantum_diagnostics.json",
        dict(
            status="post hoc / exploratory (v4: all 15 fold-runs)",
            design="V4_DESIGN.md",
            note="E9 remains underpowered; no equivalence claim. Geometric difference is descriptive.",
            n_runs=len(rows),
            all_folds=rows,
            aggregate_15=all15,
            e9_aggregate=agg,
        ),
    )
    print(pd.DataFrame(all15).to_string(index=False))


if __name__ == "__main__":
    main()
