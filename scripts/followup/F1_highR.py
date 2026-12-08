"""F1 at high acceleration: oracle-ROI and texture classifiers at R = 12 and 16.

POST HOC / EXPLORATORY.  This is the F1 pipeline of
``F1_spatial_classifier.py`` applied to the high-R reconstructions.  It reuses
the frozen folds, E4 PCA/tuning grid and QP SVM, and changes only the
acceleration and the M2 stopping point.  The feature maps are the same two
fixed in F1_DESIGN.md: the oracle-localised ROI crop and the texture set.

The positive-control gate is not re-run; it is a property of the feature map on
original images and is read from ``F1_gate.csv``.  The ROI set passed, the
texture set failed, so the texture rows are descriptive only.

Outputs
-------
``F1_highR_oof_{roi32,texture}.csv``
``F1_highR_primary_{roi32,texture}.csv``
``F1_highR_equivalence_{roi32,texture}.csv``
``F1_highR_summary.json``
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
from scripts.followup import F1_spatial_classifier as f1
from scripts.followup.V3_recon import m1_params_for, _settings

OUT = config.RESULTS_DIR / "followup"
HIGH_R = [12, 16]


def _images(R, snr, pool, img, m2doc, n_jobs):
    from joblib import Parallel, delayed

    m1p = m1_params_for(R, snr)
    rec = m2doc[f"R{R}"]
    m2p = dict(lam=float(rec["lam"]), mu=float(rec["mu"]))
    K = int(rec["K"])

    def one(i, method):
        if method == "M0":
            xh, _ = common.reconstruct(img[i], i, "M0", R, snr, {}, use_cache=True)
        elif method == "M1":
            xh, _ = common.reconstruct(img[i], i, "M1", R, snr, m1p, use_cache=True)
        else:
            xh, _ = common.reconstruct(
                img[i], i, "M2", R, snr, m2p, settings=_settings(K), use_cache=True, tag="V4_1_F1_highR"
            )
        return xh

    out = {"original": {i: img[i] for i in pool}}
    for method in ("M0", "M1", "M2"):
        print(f"F1 high-R reconstruct R={R} {method} on {len(pool)} slices", flush=True)
        vals = Parallel(n_jobs=n_jobs)(delayed(one)(i, method) for i in pool)
        out[f"{method}_R{R}_SNR{snr}"] = dict(zip(pool, vals))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    m2doc = json.loads((OUT / "V4_1_summary.json").read_text())["summary"]
    df, img, msk, splits = common.load_all()
    pool = [int(i) for i in splits["clf_pool"]["slice_index"]]
    folds = json.loads((config.RESULTS_DIR / "folds.json").read_text())["folds"]
    if a.quick:
        # A genuine smoke test on a stratified 40-slice subset: one synthetic
        # split whose inner folds index the same 40-slice pool.  The full run
        # uses the frozen patient-disjoint folds unchanged.
        yy = df.set_index("index").loc[pool].y.to_numpy().astype(int)
        pos = np.flatnonzero(yy == 1)[:20]
        neg = np.flatnonzero(yy == -1)[:20]
        keep = np.sort(np.concatenate([pos, neg]))
        rank = {int(v): i for i, v in enumerate(keep)}
        p = [rank[int(v)] for v in pos]
        n = [rank[int(v)] for v in neg]
        tr = p[:12] + n[:12]
        te = p[12:] + n[12:]
        folds = [
            dict(
                repeat=0,
                fold=0,
                train=tr,
                test=te,
                inner=[[p[:6] + n[:6], p[6:12] + n[6:12]]],
            )
        ]
        pool = [pool[int(i)] for i in keep]
    sub = df.set_index("index").loc[pool]
    y = sub.y.to_numpy().astype(int)
    pids = sub.pid.astype(str).to_numpy()
    sidx = np.array(pool)

    gate = pd.read_csv(OUT / "F1_gate.csv").set_index("feature_set")["pass"].to_dict()
    summary = {
        "status": "post hoc / exploratory",
        "design": "F1_DESIGN.md plus V4_1_DESIGN.md for the M2* operating point",
        "feature_sets": {},
    }
    for R in HIGH_R:
        snr = config.SNR_PRIMARY
        images = _images(R, snr, pool, img, m2doc, a.n_jobs)
        conds = ["original", f"M0_R{R}_SNR{snr}", f"M1_R{R}_SNR{snr}", f"M2_R{R}_SNR{snr}"]
        f1.R, f1.SNR, f1.PRIMARY_CONDS = R, snr, conds
        for feat_name, fn in f1.FEATURE_SETS.items():
            f1.FEATURE_SET = feat_name
            print(f"F1 high-R R={R} feature={feat_name}", flush=True)
            Xs = f1.condition_features(fn, images, pool, msk, conds)
            oof, fm = f1.cv_folds(folds, Xs, y, pids, sidx, conds, a.n_jobs)
            oof.to_csv(OUT / f"F1_highR_oof_{feat_name}_R{R}.csv", index=False)
            fm.to_csv(OUT / f"F1_highR_fold_metrics_{feat_name}_R{R}.csv", index=False)
            prim = f1.primary_table(oof, fm)
            prim.to_csv(OUT / f"F1_highR_primary_{feat_name}_R{R}.csv", index=False)
            eq = f1.equivalence_table(fm)
            eq.to_csv(OUT / f"F1_highR_equivalence_{feat_name}_R{R}.csv", index=False)
            key = f"R{R}_{feat_name}"
            summary["feature_sets"][key] = {
                "R": R,
                "feature_set": feat_name,
                "gate_pass": bool(gate.get(feat_name, False)),
                "n_folds": len(folds),
                "primary": prim.to_dict("records"),
                "equivalence": eq.to_dict("records"),
            }
            print(prim[["label", "mean_diff_folds", "ci_lo", "ci_hi", "p_holm"]].to_string(index=False), flush=True)
    (OUT / "F1_highR_summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
