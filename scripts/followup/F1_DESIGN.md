# F1 design: spatially sensitive classifier

**Status: post hoc / exploratory. F1 is not pre-registered.** The E4 primary
results and D1–D7 were known before this document was written. D5 failed as a
positive control because the E4 64x64 feature map is dominated by global
intensity: blur and additive noise did not lower balanced accuracy, and
pixel-shuffling retained 0.609 against the 0.629 baseline. F1 asks whether the
E4 null survives when the classifier is given features that can see spatial
structure. Its design is fixed here, and this file is committed before any F1
result is produced.

## Cohort, folds, conditions

- Cohort: the frozen E4 classification pool, `results/splits.json`
  (`clf_pool`), 294 slices from 150 patients; labels and patient ids as in E4.
- Folds: the frozen E4 patient-disjoint folds in `results/folds.json`
  (5 outer folds x 3 repeats = 15 fold-runs; inner folds as stored). F1 uses
  these folds unchanged. No new fold is generated.
- Conditions: `original`, `M0_R4_SNR25`, `M1_R4_SNR25`, `M2_R4_SNR25`, where
  M0/M1/M2 are the committed reconstructions with the frozen hyperparameters
  in `results/hyperparams.json` at `R=4`, SNR `25 dB`.
- Oracle localisation: crops use the bounding box of the **ground-truth** tumor
  mask (figshare masks). This is an oracle-localisation assumption: a deployed
  system would have to localise the tumor with a detector, and its error is
  not modelled here. Only the bounding box is taken from the mask; the
  classifier is never given the mask itself.

## Feature sets (both fixed in advance)

Each feature map is computed from the 128x128 image. The slice crop is the
bounding box of the ground-truth mask, expanded by a fixed **8-pixel margin**
on every side and clipped to the image.

**F1-A `roi32`.** Crop the expanded bounding box, area-resize it to **32x32**
with the exact box-average resampler already used by the pipeline
(`src.data.area_resize`), and flatten. Dimension 1024. This keeps coarse
spatial layout but not fine texture.

**F1-B `texture`.** Crop the expanded bounding box, area-resize to **64x64**,
and compute a concatenated descriptor:

- HOG (`skimage.feature.hog`, `orientations=9`, `pixels_per_cell=(16,16)`,
  `cells_per_block=(2,2)`, `block_norm='L2-Hys'`): 9 blocks x 4 cells x 9 = 324.
- LBP histograms (`skimage.feature.local_binary_pattern`), normalised to sum
  to one: `P=8, R=1, method='uniform'` (10 bins) and `P=16, R=2,
  method='uniform'` (18 bins): 28.
- First-order statistics of the 32x32 area-resized crop: mean, standard
  deviation, skewness, kurtosis, min, max, and the 10th/25th/75th/90th
  percentiles: 10.
- Total dimension 362.

**Not run: F1-C (CNN).** A small CNN on the ROI crop is listed as optional in
the task. It is not run: it is not needed to test the gate, and adding a
stochastic model would complicate the patient-disjoint comparison. This is
recorded here in advance so its absence is not mistaken for a failed run.

## Classifier

Exactly the E4 path, so the only change is the features:

- centre the training features (E4 PCA, `src.pca.PCA`, refitted on every
  training fold and every inner training fold);
- inner 3-fold selection of `(C, g)` on the training fold only, using the E4
  grid `config.C_GRID` and `config.G_GRID` and the E4 tuning routine
  (`experiments.e4_diag.tune`);
- final fit with the hand-written class-balanced QP SVM (`src.svm.SVM_QP`).
- Both E4 kernels (RBF and linear) are run. **Primary is RBF.**

No feature standardisation is added, and no feature-set-specific tuning grid
is used. The same folds, grid and classifier are used for every feature set and
condition.

## Gate for a usable positive control (fixed in advance)

For each feature set, evaluate Protocol A original-image balanced accuracy and
the three degraded variants below. A feature set counts as
**positive-control-validated** only if all three gates pass:

1. **Signal.** Unshuffled original-image BA is at least **0.05 above the E4
   baseline of 0.629**, i.e. BA >= 0.679. If no feature set clears this, the
   paper says so plainly and does not call F1 informative.
2. **Spatial dependence.** Pixel-shuffled-ROI BA is at least **0.05 below** the
   unshuffled BA. Pixel shuffling permutes the pixels inside the expanded
   bounding box (fixed seed `GLOBAL_SEED + slice_index`), so the ROI histogram
   is exactly preserved but all spatial structure is destroyed.
3. **Degradation sensitivity.** Gaussian blur at `sigma = 2` and `sigma = 4`
   (applied to the 128x128 image before feature extraction) lowers BA relative
   to `sigma = 0` in the expected monotone direction (`BA(0) > BA(2) > BA(4)`),
   and the patient-clustered paired difference CI excludes zero for at least
   one of the two contrasts, or both paired mean differences are negative with
   at least 75% of the bootstrap mass below zero. Otherwise the gate fails.

The gate is evaluated on the original images (no reconstruction), so it is
independent of the M0/M1/M2 comparison. A feature set that fails any gate is
reported as a failed positive control; its M0/M1/M2 comparison is still
reported as exploratory but carries no evidential weight about spatial
quality.

## Inference if a feature set passes the gate

- Design: E4 primary cell, `R=4`, 25 dB, conditions `original`, `M0`, `M1`,
  `M2`, Protocol A and Protocol B (train on original, project reconstructions
  onto the original training-fold PCA basis).
- Metrics: balanced accuracy and macro-F1.
- Paired tests: Nadeau-Bengio corrected t over the 15 fold-runs, Holm within
  each metric-protocol family, patient-clustered bootstrap CIs over the 294
  slices (patients as clusters).
- Equivalence: TOST at a **+/-0.03 balanced-accuracy margin** (post hoc),
  MDE at 80% power.
- Chance: two-sided permutation test against 0.5 with **10,000 permutations**;
  the p floor is `1/10000 = 1e-4`, reported as `p < 1e-4` when no permutation
  is as extreme as the observed value.

**Pre-declared within F1 (primary):** balanced accuracy, Protocol A, and the
three comparisons `M1-M0`, `M2-M0`, `M2-M1`, Holm-corrected as a family of
three. Everything else (macro-F1, Protocol B, the remaining pairs, the gate
variants, per-feature-set differences) is **exploratory**.

## Decision rule for the paper

- If a feature set passes the gate and `M2-M0` has a CI excluding zero in the
  expected direction: reconstruction fidelity does transfer once the
  classifier can see spatial detail. The abstract, Discussion and Conclusion
  are revised; the E4 null becomes "null for a global-intensity feature map".
- If a feature set passes the gate and the difference is still null: report
  TOST and MDE; the null is now far more informative about spatial quality.
- If no feature set passes the gate: say so, keep the E4 caveat, and do not
  call the E4 null informative about spatial image quality.

## Outputs

- `results/followup/F1_gate.csv` — one row per feature set: original BA,
  pixel-shuffle BA, blur sigma=2/4 BA, gate flags.
- `results/followup/F1_fold_metrics.csv`, `F1_oof.csv` — inference outputs for
  passing feature sets.
- `results/followup/F1_primary.csv`, `F1_equivalence.csv`, `F1_chance.csv`.
- `results/followup/F1_summary.json` — gate verdict, design commit hash and
  timestamp, and the claim the paper is allowed to make.
