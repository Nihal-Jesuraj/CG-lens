"""D6: how much does slice-level CV inflate balanced accuracy?

POST HOC / EXPLORATORY.  The paper uses patient-disjoint folds.  This script
runs the *same E4 pipeline* twice on the same slices, features and labels:

  * patient-disjoint ``StratifiedGroupKFold`` (the frozen folds in
    ``results/folds.json``), and
  * ordinary slice-level ``StratifiedKFold`` with the same 5-fold x 3-repeat
    structure.

The only intended difference is the split unit, so the patient-disjoint arm
reproduces E4's original-image balanced accuracy (0.629), and the slice-level
arm is the leakage-inflated number to report.  The earlier version of this
script used ``StandardScaler`` + sklearn PCA + a fixed ``SVC(C=10)``, which is
why its 0.730 baseline did not match E4.

Outputs:
  results/followup/D6_leakage_demo.csv
  results/followup/D6_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from scripts.followup.e4_pipeline import (
    features,
    fit_score,
    load_pool,
    patient_disjoint_folds,
    slice_inner_folds,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=config.OUTER_REPEATS)
    ap.add_argument("--folds", type=int, default=config.OUTER_FOLDS)
    a = ap.parse_args()

    out_dir = config.RESULTS_DIR / "followup"
    out_dir.mkdir(parents=True, exist_ok=True)

    _df, img, pool, y, groups = load_pool()
    X = features(img, pool)

    folds = patient_disjoint_folds()
    rows = []

    for fo in folds:
        tr, te = np.array(fo["train"]), np.array(fo["test"])
        score, C, g, k = fit_score(X, y, tr, te, fo["inner"])
        rows.append(
            dict(
                scheme="patient-disjoint",
                repeat=fo["repeat"],
                fold=fo["fold"],
                n_slices=len(pool),
                n_patients=len(set(groups)),
                C=C,
                g=g,
                k_pca=k,
                balanced_accuracy=score,
            )
        )

    for r in range(a.repeats):
        cv = StratifiedKFold(
            n_splits=a.folds, shuffle=True, random_state=config.GLOBAL_SEED + r
        )
        for f, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y)):
            inner = slice_inner_folds(y[tr], r, f)
            score, C, g, k = fit_score(X, y, tr, te, inner)
            rows.append(
                dict(
                    scheme="slice-level",
                    repeat=r,
                    fold=f,
                    n_slices=len(pool),
                    n_patients=len(set(groups)),
                    C=C,
                    g=g,
                    k_pca=k,
                    balanced_accuracy=score,
                )
            )

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "D6_leakage_demo.csv", index=False)

    means = out.groupby("scheme").balanced_accuracy.mean()
    inflation = float(means.get("slice-level", np.nan) - means.get("patient-disjoint", np.nan))

    e4 = pd.read_csv(config.RESULTS_DIR / "e4_fold_metrics.csv")
    e4_base = float(
        e4[(e4.model == "rbf") & (e4.protocol == "A") & (e4.condition == "original")]
        .balanced_accuracy.mean()
    )
    reproduced = bool(np.isclose(means.get("patient-disjoint", np.nan), e4_base, atol=1e-9))

    (out_dir / "D6_summary.json").write_text(
        json.dumps(
            dict(
                status="post hoc / exploratory",
                design="same E4 features, per-fold tuning and QP SVM; only the split unit differs",
                params=vars(a),
                mean_by_scheme=means.to_dict(),
                sd_by_scheme=out.groupby("scheme").balanced_accuracy.std(ddof=1).to_dict(),
                inflation_slice_minus_patient=inflation,
                e4_original_balanced_accuracy=e4_base,
                patient_disjoint_reproduces_e4=reproduced,
            ),
            indent=1,
        )
    )

    print(out.groupby("scheme").balanced_accuracy.agg(["mean", "std"]).to_string())
    print(f"E4 original BA: {e4_base:.6f}  reproduced: {reproduced}")
    print(f"slice-level minus patient-disjoint: {inflation:+.4f}")


if __name__ == "__main__":
    main()
