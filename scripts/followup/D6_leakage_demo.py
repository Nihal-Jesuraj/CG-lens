"""D6: how much does slice-level CV inflate balanced accuracy?

NOT RUN FOR THE PAPER. The paper uses patient-disjoint folds. This script runs
the same features and classifier twice: once with patient-disjoint
``StratifiedGroupKFold`` and once with ordinary slice-level ``StratifiedKFold``.
The gap is a direct leakage demonstration for this dataset.

Output: results/followup/D6_leakage_demo.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import common


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    out_dir = config.RESULTS_DIR / "followup"
    out_dir.mkdir(parents=True, exist_ok=True)

    df, img, _msk, splits = common.load_all()
    pool = list(splits["clf_pool"]["slice_index"])
    if a.quick:
        pool = common.pick_quick(df, pool, 40)
    sub = df.set_index("index").loc[pool]
    y = sub.y.to_numpy().astype(int)
    groups = sub.pid.to_numpy()
    X = np.stack([common.feature(img[i]) for i in pool])

    rows = []
    for r in range(a.repeats):
        pg = StratifiedGroupKFold(
            n_splits=a.folds, shuffle=True, random_state=config.GLOBAL_SEED + r
        )
        sl = StratifiedKFold(
            n_splits=a.folds, shuffle=True, random_state=config.GLOBAL_SEED + r
        )
        for scheme, cv in (("patient-disjoint", pg), ("slice-level", sl)):
            scores = []
            split_args = (X, y, groups) if scheme == "patient-disjoint" else (X, y)
            for tr, te in cv.split(*split_args):
                if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                    continue
                clf = make_pipeline(
                    StandardScaler(),
                    PCA(n_components=config.PCA_VAR, svd_solver="full"),
                    SVC(kernel="rbf", class_weight="balanced", C=10.0, gamma="scale"),
                )
                clf.fit(X[tr], y[tr])
                scores.append(balanced_accuracy_score(y[te], clf.predict(X[te])))
            rows.append(
                dict(
                    scheme=scheme,
                    repeat=r,
                    n_slices=len(pool),
                    n_patients=len(set(groups)),
                    balanced_accuracy=float(np.mean(scores)),
                )
            )

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "D6_leakage_demo.csv", index=False)
    means = out.groupby("scheme").balanced_accuracy.mean()
    inflation = float(means.get("slice-level", np.nan) - means.get("patient-disjoint", np.nan))
    (out_dir / "D6_summary.json").write_text(
        json.dumps(
            dict(
                status="post hoc / exploratory",
                params=vars(a),
                mean_by_scheme=means.to_dict(),
                inflation_slice_minus_patient=inflation,
            ),
            indent=1,
        )
    )
    print(out.groupby("scheme").balanced_accuracy.agg(["mean", "std"]).to_string())
    print(f"slice-level minus patient-disjoint: {inflation:+.4f}")


if __name__ == "__main__":
    main()
