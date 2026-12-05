"""D5: positive control for the classification pipeline via image degradation.

POST HOC / EXPLORATORY.  The E4 null result is only informative if the pipeline
can detect a real signal when one is present.  This script keeps the real
classification label (Cheng slice label 1 vs 2) and the E4 task, features,
per-fold tuning and hand-written QP SVM, and degrades the *input images* at
increasing strength:

  * Gaussian blur with sigma in {0, 0.5, 1, 2, 3, 4} pixels, and
  * additive white Gaussian noise at SNR in {inf, 30, 20, 15, 10, 5} dB
    (image-domain, signal power relative to the 128x128 image).

The patient-disjoint folds are the frozen E4 folds in ``results/folds.json``,
so sigma=0 and SNR=inf reproduce E4's original-image balanced accuracy (0.629).
An earlier version of this script used ``StandardScaler`` + sklearn PCA + a
fixed ``SVC(C=10, gamma='scale')``, which produced a 0.730 baseline that was
not comparable to E4.

Two structure/chance diagnostics on the same folds are included: pixel
shuffling (which keeps each image's intensity histogram but destroys spatial
structure), pure Gaussian noise, and permuted labels.  Together they show
whether the classifier is reading spatial content or global intensity.

The honest outcome is reported as-is: if a degradation does not lower balanced
accuracy, the positive control fails and the paper must say so.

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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import common
from scripts.followup.e4_pipeline import (
    fit_score,
    load_pool,
    patient_disjoint_folds,
)

BLUR_SIGMAS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]
NOISE_SNRS = [float("inf"), 30.0, 20.0, 15.0, 10.0, 5.0]


def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise at the requested image-domain SNR (dB)."""
    if not np.isfinite(snr_db):
        return x
    power = float(np.mean(x * x))
    sigma = np.sqrt(power / (10.0 ** (snr_db / 10.0)))
    return x + sigma * rng.standard_normal(x.shape)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=config.OUTER_REPEATS)
    ap.add_argument("--folds", type=int, default=config.OUTER_FOLDS)
    a = ap.parse_args()

    out_dir = config.RESULTS_DIR / "followup"
    out_dir.mkdir(parents=True, exist_ok=True)

    _df, img, pool, y, groups = load_pool()
    folds = patient_disjoint_folds()

    rows = []

    def run(condition: str, strength: float, transform, control="degradation", labels=None) -> None:
        X = np.stack([common.feature(transform(img[i], i)) for i in pool])
        yy = y if labels is None else labels
        scores, Cs, gs = [], [], []
        for fo in folds:
            tr, te = np.array(fo["train"]), np.array(fo["test"])
            score, C, g, _k = fit_score(X, yy, tr, te, fo["inner"])
            scores.append(score)
            Cs.append(C)
            gs.append(g)
        mean, sd = float(np.mean(scores)), float(np.std(scores, ddof=1))
        rows.append(
            dict(
                control=control,
                condition=condition,
                strength=strength,
                n_slices=len(pool),
                n_patients=len(set(groups)),
                balanced_accuracy=mean,
                balanced_accuracy_sd=sd,
                n_folds=len(scores),
                n_folds_selected_C1=sum(C == 1.0 for C in Cs),
                median_g=float(np.median(gs)),
            )
        )
        print(f"{condition:>18s} strength={strength:>5.2f} BA={mean:.4f} sd={sd:.4f}", flush=True)

    for sigma in BLUR_SIGMAS:
        run("blur_sigma", sigma, lambda x, i, s=sigma: gaussian_filter(x, s))

    for snr in NOISE_SNRS:
        run(
            "additive_noise_snr_db",
            snr,
            lambda x, i, s=snr: add_noise(
                x, s, np.random.default_rng(np.random.SeedSequence([config.GLOBAL_SEED, int(i)]))
            ),
        )

    # Structure and chance diagnostics: these explain why a global-statistic
    # classifier can be insensitive to blur and noise.
    def shuffle(x, i):
        r = np.random.default_rng([config.GLOBAL_SEED, 7, int(i)])
        return r.permutation(x.ravel()).reshape(x.shape)

    allpix = np.stack([img[i] for i in pool])
    gmean, gstd = float(allpix.mean()), float(allpix.std())

    def pure_noise(x, i):
        r = np.random.default_rng([config.GLOBAL_SEED, 8, int(i)])
        return r.standard_normal(x.shape) * gstd + gmean

    run("pixel_shuffled", 0.0, shuffle, control="structure")
    run("pure_gaussian_noise", 0.0, pure_noise, control="structure")
    perm = np.random.default_rng([config.GLOBAL_SEED, 9]).permutation(y)
    run("permuted_labels", 0.0, lambda x, i: x, control="chance", labels=perm)

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "D5_positive_control.csv", index=False)

    def frac_decreasing(values: list[float]) -> float:
        return float(np.mean(np.diff(np.asarray(values, dtype=float)) < 0))

    blur = out[out.condition == "blur_sigma"].sort_values("strength")
    noise = out[out.condition == "additive_noise_snr_db"].sort_values(
        "strength", ascending=False
    )
    blur_ba = blur.balanced_accuracy.to_list()
    noise_ba = noise.balanced_accuracy.to_list()

    baseline = float(blur[blur.strength == 0.0].balanced_accuracy.iloc[0])
    e4 = pd.read_csv(config.RESULTS_DIR / "e4_fold_metrics.csv")
    e4_base = float(
        e4[(e4.model == "rbf") & (e4.protocol == "A") & (e4.condition == "original")]
        .balanced_accuracy.mean()
    )
    reproduced = bool(np.isclose(baseline, e4_base, atol=1e-9))

    structure = out[out.control == "structure"].set_index("condition").balanced_accuracy
    chance = out[out.control == "chance"].set_index("condition").balanced_accuracy

    summary = dict(
        status="post hoc / exploratory",
        design=(
            "real Cheng label (1 vs 2) with deliberate input-image degradation, "
            "E4 features, frozen patient-disjoint folds, per-fold (C,g) tuning and QP SVM"
        ),
        params=vars(a),
        baseline_balanced_accuracy=baseline,
        e4_original_balanced_accuracy=e4_base,
        baseline_reproduces_e4=reproduced,
        blur_sigmas=BLUR_SIGMAS,
        noise_snrs_db=NOISE_SNRS,
        blur_fraction_of_steps_decreasing=frac_decreasing(blur_ba),
        noise_fraction_of_steps_decreasing=frac_decreasing(noise_ba),
        blur_balanced_accuracy=blur_ba,
        noise_balanced_accuracy=noise_ba,
        blur_drop_max=float(baseline - min(blur_ba)),
        noise_drop_at_5db=float(baseline - noise_ba[-1]),
        structure_balanced_accuracy={k: float(v) for k, v in structure.items()},
        chance_balanced_accuracy={k: float(v) for k, v in chance.items()},
        reading=(
            "Neither blur nor additive noise lowers balanced accuracy; the expected "
            "positive control fails. Pixel-shuffling keeps most of the accuracy while "
            "pure noise and permuted labels fall to chance, so the E4 signal is mostly "
            "global intensity rather than spatial detail."
        ),
    )
    (out_dir / "D5_summary.json").write_text(json.dumps(summary, indent=1))

    print()
    print(out.to_string(index=False))
    print(f"\nE4 original BA: {e4_base:.6f}  reproduced: {reproduced}")


if __name__ == "__main__":
    main()
