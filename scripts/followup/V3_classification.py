"""V3 high-acceleration classification at R = 12 and 16.

EXPLORATORY.  The design is ``V3_DESIGN.md``.  This script reuses the frozen E4
patient-disjoint folds, 64x64 area-averaged features, inner (C, g) tuning and
hand-written QP SVM.  It changes only the acceleration and the reconstruction
method.  Protocol A (train and test on the same reconstruction level) is the
primary comparison; no Protocol B is run here.

Outputs:
  results/followup/V3_highR_classification.csv
  results/followup/V3_highR_classification_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import common, metrics, recon
from src import mri_ops as mo
from src import wavelet as wv
from scripts.followup.e4_pipeline import fit_score, load_pool, patient_disjoint_folds
from scripts.followup.D4_e4_inference import nb_se
from scripts.followup.V3_recon import HIGH_R, load_v3_params, m1_params_for, _settings

OUT = config.RESULTS_DIR / "followup"


def _m2_k(R, snr):
    p = OUT / "V3_m2star_selection.csv"
    if not p.exists():
        return config.IRLS_OUTER_MAX
    d = pd.read_csv(p)
    sub = d[(d.R == R) & d.selected]
    sub = sub[pd.to_numeric(sub.snr, errors="coerce") == float(snr)] if math.isfinite(snr) else sub[sub.snr.astype(str) == "inf"]
    return int(sub.K.iloc[0]) if not sub.empty else config.IRLS_OUTER_MAX


def _wavelet_lam(R, snr):
    p = OUT / "V3_wavelet_summary.json"
    if not p.exists():
        raise SystemExit("run V3_recon.py --stage wavelet first")
    d = json.loads(p.read_text())["best"]
    key = f"R{R}_SNR{'inf' if not math.isfinite(snr) else int(snr)}"
    return float(d[key]["lam"])


def _recon_one(i, x, method, R, snr, params, cap, lam):
    if method == "M0":
        M, y = mo.simulate(x, R, snr, i)
        return recon.zero_filled(y, M)
    if method == "M1":
        xh, _ = common.reconstruct(x, i, "M1", R, snr, params, tag="V3_highR_clf")
        return xh
    if method == "M2":
        xh, _ = common.reconstruct(
            x, i, "M2", R, snr, params, settings=_settings(cap),
            use_cache=True, tag="V3_highR_clf",
        )
        return xh
    if method == "WAVELET":
        M, y = mo.simulate(x, R, snr, i)
        xh, _ = wv.fista(y, M, lam, outer=400, rtol=1e-6)
        return xh
    raise ValueError(method)


def _recon_pool(method, R, snr, pool, img, params, cap, lam, n_jobs):
    return Parallel(n_jobs=n_jobs)(
        delayed(_recon_one)(i, img[i], method, R, snr, params, cap, lam) for i in pool
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    _df, img, pool, y, groups = load_pool()
    folds = patient_disjoint_folds()
    if a.quick:
        folds = folds[:2]
    snr = config.SNR_PRIMARY
    m2 = load_v3_params()
    X_orig = np.stack([common.feature(img[i]) for i in pool])
    conds = [("original", None, X_orig)]
    for R in HIGH_R:
        for method in ("M0", "M1", "M2", "WAVELET"):
            print(f"V3 classification reconstruct R={R} {method} on {len(pool)} slices", flush=True)
            if method == "M0":
                imgs = _recon_pool(method, R, snr, pool, img, None, None, None, a.n_jobs)
            elif method == "M1":
                imgs = _recon_pool(method, R, snr, pool, img, m1_params_for(R, snr), None, None, a.n_jobs)
            elif method == "M2":
                imgs = _recon_pool(method, R, snr, pool, img, dict(m2[(R, snr)]), _m2_k(R, snr), None, a.n_jobs)
            else:
                imgs = _recon_pool(method, R, snr, pool, img, None, None, _wavelet_lam(R, snr), a.n_jobs)
            X = np.stack([common.feature(xh) for xh in imgs])
            conds.append((f"{method}_R{R}_SNR25", R, X))

    rows = []
    for cond, R, X in conds:
        for fo in folds:
            tr, te = np.array(fo["train"]), np.array(fo["test"])
            ba, C, g, k = fit_score(X, y, tr, te, fo["inner"])
            rows.append(
                dict(
                    condition=cond,
                    R=R,
                    protocol="A",
                    model="rbf",
                    repeat=fo["repeat"],
                    fold=fo["fold"],
                    balanced_accuracy=float(ba),
                    C=float(C),
                    g=float(g),
                    k_pca=int(k),
                    n_train=int(len(tr)),
                    n_test=int(len(te)),
                    n_slices=len(pool),
                    n_patients=len(set(groups)),
                )
            )
            print(f"{cond:>18s} r{fo['repeat']}f{fo['fold']} BA={ba:.4f}", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(OUT / "V3_highR_classification.csv", index=False)

    summary = []
    base = d[d.condition == "original"]
    for cond, g in d.groupby("condition"):
        g = g.merge(base[["repeat", "fold", "balanced_accuracy"]], on=["repeat", "fold"], suffixes=("", "_orig"))
        diff = (g.balanced_accuracy - g.balanced_accuracy_orig).to_numpy(dtype=float)
        J = len(diff)
        mean = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1)) if J > 1 else float("nan")
        n_train = float(g.n_train.mean())
        n_test = float(g.n_test.mean())
        se = nb_se(sd, n_train, n_test, J) if J > 1 else float("nan")
        mde = (1.96 + 0.8416) * se if np.isfinite(se) else float("nan")
        summary.append(
            dict(
                condition=cond,
                n_folds=J,
                ba_mean=float(g.balanced_accuracy.mean()),
                ba_sd=float(g.balanced_accuracy.std(ddof=1)),
                delta_vs_original=mean,
                delta_sd=sd,
                delta_ci_lo=mean - 1.96 * se if np.isfinite(se) else float("nan"),
                delta_ci_hi=mean + 1.96 * se if np.isfinite(se) else float("nan"),
                nb_se=se,
                mde_alpha05_power80=mde,
            )
        )
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "V3_highR_classification_summary.csv", index=False)
    common.write_json(
        OUT / "V3_highR_classification_summary.json",
        dict(
            status="exploratory (v3 design committed before run)",
            design="V3_DESIGN.md",
            snr=snr,
            protocol="A",
            note="M2 uses the validation-selected K from V3_m2star_selection.csv; wavelet lambda from V3_wavelet_summary.json",
            summary=s.to_dict("records"),
        ),
    )
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
