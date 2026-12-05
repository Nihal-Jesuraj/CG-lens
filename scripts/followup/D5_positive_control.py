"""D5: positive control for the classification pipeline via image degradation.

POST HOC / EXPLORATORY. The E4 null result is only informative if the pipeline
can detect a real signal when one is present.  The earlier draft used a
tumour-area median split, but ROI area is essentially preserved by
reconstruction, so that label cannot show sensitivity to image quality.  This
version instead keeps the real classification label (slice label 1 vs 2) and
degrades the *input images* at increasing strength:

  * Gaussian blur with sigma in {0, 0.5, 1, 2, 3, 4} pixels, and
  * additive white Gaussian noise at SNR in {inf, 30, 20, 15, 10, 5} dB
    (image-domain, signal power relative to the 128x128 image).

The same patient-disjoint 5-fold CV repeated 3 times, the same features and the
same RBF SVM are used throughout.  A monotone drop in balanced accuracy as the
degradation strengthens shows that the pipeline has power to detect signal loss;
a flat curve would indicate a broken feature/classifier chain rather than a null
reconstruction effect.

Outputs:
  results/followup/D5_positive_control.csv
  results/followup/D5_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import common

BLUR_SIGMAS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]
NOISE_SNRS = [float("inf"), 30.0, 20.0, 15.0, 10.0, 5.0]


def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise at the requested image-domain SNR (dB)."""
    if not np.isfinite(snr_db):
        return x
    power = float(np.mean(x * x))
    sigma = np.sqrt(power / (10.0 ** (snr_db / 10.0)))
    return x + sigma * rng.standard_normal(x.shape)


def make_cv(folds: int, seed: int):
    return StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)


def evaluate(X, y, groups, folds: int, repeats: int) -> tuple[float, float, list[float]]:
    scores = []
    for r in range(repeats):
        cv = make_cv(folds, config.GLOBAL_SEED + r)
        for tr, te in cv.split(X, y, groups):
            if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                continue
            clf = make_pipeline(
                StandardScaler(),
                PCA(n_components=config.PCA_VAR, svd_solver="full"),
                SVC(kernel="rbf", class_weight="balanced", C=10.0, gamma="scale"),
            )
            clf.fit(X[tr], y[tr])
            scores.append(balanced_accuracy_score(y[te], clf.predict(X[te])))
    return float(np.mean(scores)), float(np.std(scores, ddof=1)), scores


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
        pool = common.pick_quick(df, pool, 60)
    meta = df.set_index("index")
    y = meta.loc[pool, "y"].to_numpy(dtype=int)
    groups = meta.loc[pool, "pid"].astype(str).to_numpy()

    rng = np.random.default_rng(config.GLOBAL_SEED)
    rows = []

    def run(condition: str, strength: float, transform) -> None:
        X = np.stack([common.feature(transform(img[i], i)) for i in pool])
        mean, sd, scores = evaluate(X, y, groups, a.folds, a.repeats)
        rows.append(
            dict(
                control="degradation",
                condition=condition,
                strength=strength,
                n_slices=len(pool),
                n_patients=len(set(groups)),
                balanced_accuracy=mean,
                balanced_accuracy_sd=sd,
                n_folds=len(scores),
            )
        )
        print(f"{condition:>18s} strength={strength:>5.2f} BA={mean:.4f} sd={sd:.4f}", flush=True)

    for sigma in BLUR_SIGMAS:
        run("blur_sigma", sigma, lambda x, i, s=sigma: gaussian_filter(x, s))

    for snr in NOISE_SNRS:
        run(
            "additive_noise_snr_db",
            snr,
            lambda x, i, s=snr: add_noise(x, s, np.random.default_rng(np.random.SeedSequence([config.GLOBAL_SEED, int(i)]))),
        )

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "D5_positive_control.csv", index=False)

    def frac_decreasing(values: list[float]) -> float:
        return float(np.mean(np.diff(np.asarray(values, dtype=float)) < 0))

    blur_ba = (
        out[out.condition == "blur_sigma"].sort_values("strength").balanced_accuracy.to_list()
    )
    noise_ba = (
        out[out.condition == "additive_noise_snr_db"]
        .sort_values("strength", ascending=False)
        .balanced_accuracy.to_list()
    )

    base_row = out[(out.condition == "blur_sigma") & np.isclose(out.strength.astype(float), 0.0)]
    baseline = float(base_row.balanced_accuracy.iloc[0])
    summary = dict(
        status="post hoc / exploratory",
        params=vars(a),
        design="real label (1 vs 2) with deliberate input-image degradation",
        baseline_balanced_accuracy=baseline,
        blur_sigmas=BLUR_SIGMAS,
        noise_snrs_db=NOISE_SNRS,
        blur_fraction_of_steps_decreasing=frac_decreasing(blur_ba),
        noise_fraction_of_steps_decreasing=frac_decreasing(noise_ba),
        blur_balanced_accuracy=blur_ba,
        noise_balanced_accuracy=noise_ba,
    )
    (out_dir / "D5_summary.json").write_text(json.dumps(summary, indent=1))

    print()
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
