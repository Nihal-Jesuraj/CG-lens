# Follow-up analyses D1--D7 and F1

These analyses were run **after** the primary results were known. They are post hoc /
exploratory and do not change any frozen table or `results/hyperparams.json`. The paper
labels them as sensitivity analyses and cites the files below.

## D1 -- M2 outer-iteration budget (`D1_converged_m2.py`)

Re-solved all 79 evaluation slices at 25 dB and noise-free with a 150-outer budget
(five times the committed cap) and inner tolerance 1e-8.

- At 25 dB, none of the R=4/6/8 slices converged and only 1/79 converged at R=2.
- At 25 dB the median PSNR change is -0.020 to -0.037 dB and the worst slice is
  -0.15 dB, but all 79 slices peak before iteration 30 (median 1--5, p90 <= 8).
  Peak-to-endpoint drops reach 1.1--2.6 dB.
- Noise-free slices did converge (100% at R=2--6), but PSNR fell by 0.35--1.52 dB:
  the converged TV solution over-smooths relative to the first few iterates.
- Claim: M2 is not converged TV even at five times the cap. The cap is not the
  limiting factor; the IRLS endpoint is already past its best iterates, so a
  longer solve does not improve PSNR.

### D1b -- per-slice peak distribution (`D1b_peak_iteration.py`)

Re-solved the 25 dB cells with iterates stored to resolve the mean-vs-tail
question in D1.

- Peak iteration: median 1 (R=2), 2 (R=4), 3 (R=6), 5 (R=8); p90 <= 8; 100% of
  slices peak before the 30-iteration cap.
- Median final change: -0.020 (R=2), -0.037 (R=4), -0.035 (R=6), -0.031 (R=8) dB.
- Worst final change: -0.15 dB (R=4); maximum peak-to-endpoint drop 1.1--2.6 dB.
- Claim: the distribution is skewed; the early IRLS iterates are the best ones,
  and both the 30- and 150-iteration endpoints are worse.

### D1c -- early stopping at 3 or 5 outer iterations (`D1c_early_stopping.py`)

Stopped M2 at 3 or 5 outer IRLS iterations on all 79 evaluation slices at 25 dB,
for every R, and compared with the frozen 30-iteration result.

- R=4: PSNR +0.79/+0.57 dB, SSIM +0.001/+0.002, ROI-NMSE slightly lower, and
  99/157 matvecs versus 657.
- The PSNR gain is positive at every R: +0.75/+0.50 (R=2), +0.53/+0.45 (R=6),
  +0.14/+0.26 dB (R=8). SSIM is slightly higher at R=2/4 and 0.01--0.03 lower at
  R=6/8.
- Claim: 3--5 iterations are the best PSNR operating point measured, at 15--26%
  of the frozen matvec cost; the 30-iteration endpoint is not the best
  cost--fidelity point.

## D2 -- M2 mu-grid upper edge (`D2_mu_grid_extension.py`)

Re-tuned M2 on `recon_val` with `mu=1e-1` added; committed hyperparameters untouched.

- At R=2, 25 dB the selected mu moves to the new edge and validation PSNR rises
  0.389 dB; at R=4, 25 dB it rises 0.266 dB.
- R=6 and R=8, and all noise-free cells, are unchanged.
- Claim: the frozen upper edge was binding at low R with noise, so committed M2 is
  slightly under-tuned there; the correction would strengthen, not weaken, M2.

## D3 -- M1 CG tolerance (`D3_m1_tight_rtol.py`)

Re-solved M1 at `rtol=1e-10`, `maxit=5000` on all 79 slices.

- PSNR changes by at most 0.075 dB; at 25 dB the change is at most 2e-5 dB for
  R=2--6 and 0.073 dB at R=8 (where the loose solve takes only two matvecs).
- Matvecs rise from about 2 (loose, noise-free) to 19--52; the relative residual
  falls from 3e-2--1e-1 to 1e-9--4e-5, while image error is essentially unchanged.
- Claim: M1's collapse to the zero-filled image is a genuine tiny-lambda effect,
  not a loose-tolerance artifact; the ranking is unchanged.

## D4 -- chance, MDE and TOST for E4 (`D4_e4_inference.py`)

- Permutation test (10,000 permutations) rejects chance 0.5 in every primary
  condition and protocol (`p<1e-4`).
- TOST with a post hoc +/-0.03 BA margin: all six Protocol B pairs and four of six
  Protocol A pairs are equivalent at alpha=0.05 (uncorrected); exceptions are
  M0--M2 (p=0.057) and M1--M2 (p=0.062) in Protocol A.
- MDE at 80% power is 0.013--0.049.
- Claim: the classifier is above chance, and the data exclude reconstruction
  effects larger than about 0.03 in most cells.

## D5 -- positive control (`D5_positive_control.py`)

Real Cheng slice label (1 vs 2) with the **E4 pipeline**: E4 features, frozen
patient-disjoint folds, per-fold (C,g) tuning and the hand-written QP SVM. The
clean baseline reproduces E4's original-image BA of 0.629 exactly. An earlier
version used StandardScaler + sklearn PCA + fixed SVC(C=10) and produced 0.730;
that baseline was not comparable to E4 and is superseded.

- Additive noise from 30 to 5 dB: BA 0.629 -> 0.643; not monotone.
- Gaussian blur sigma 0--4: BA 0.629 -> 0.656; not monotone.
- Structure control: pixel-shuffling keeps 0.609; pure Gaussian noise gives 0.529;
  permuted labels give 0.529.
- Claim: the positive control **fails**. Blur and noise preserve the global
  intensity statistics that carry most of the separable signal, so D5 cannot
  certify that the pipeline would detect reconstruction-induced spatial loss.
  This is a limitation on the E4 null, not support for it.

## D6 -- patient leakage (`D6_leakage_demo.py`)

Same E4 features, per-fold tuning and QP SVM; patient-disjoint versus slice-level CV.

- Patient-disjoint BA = 0.629 (exactly E4's original-image cell); slice-level
  BA = 0.716; inflation = +0.087.
- Claim: random slice splits overstate balanced accuracy by about 0.09 on the E4
  task, which is why the paper uses patient-disjoint folds.

## D7 -- independent TV solvers and phase/Rician (`D7_optional_solvers.py`)

ADMM and Chambolle--Pock for anisotropic TV, plus complex phase/Rician simulation.

- Self-tests pass: both solvers match a SLSQP reference objective to 6e-15, the
  constant fixed point to 6e-16, the noiseless phase magnitude to 1e-15, and the
  wavelet FISTA zero-lambda case to 4e-16.
- The first run inherited M2's lambda=0.01. D7b (`D7b_matched_lambda.py`)
  re-tuned lambda separately for each solver on all 30 `recon_val` slices with the
  frozen M2 grid and edge rule, then reran the six evaluation slices. Best lambda:
  ADMM 3.16e-4, PDHG 1e-4 (its lower extension was worse).
- With matched lambda, R=4, 25 dB, six slices: PSNR 31.59 (ADMM), 31.29 (PDHG),
  30.77 (M2) dB; SSIM 0.853, 0.850, 0.911; ROI-NMSE 0.00407, 0.00424, 0.00467.
- Phase + Rician noise (M1 baseline): +0.46 dB with the matched mask, -0.52 dB
  when simulation and reconstruction masks differ; noiseless phase +0.94 dB.
- Claim: the earlier 0.24--0.37 dB PSNR deficit came from the inherited lambda,
  not from IRLS solving TV better. With matched tuning the independent solvers
  lead in PSNR and ROI-NMSE, while M2's 0.058--0.062 higher SSIM reflects stronger
  smoothing. M2 is not the PSNR leader under matched tuning.

## F1 -- spatially sensitive classifier (`F1_spatial_classifier.py`)

Designed in `F1_DESIGN.md` and committed at `72be8f5` on 2026-12-05 13:39 +0530,
before the run. Post hoc, not pre-registered. Same frozen folds, E4 PCA/tuning and
QP SVM; only the features change. The ROI is the ground-truth mask bounding box
plus 8 px, area-resized to 32x32 (oracle localisation).

- ROI-crop gate: original 0.911, pixel-shuffled 0.641, blur sigma=2 0.904,
  sigma=4 0.838; all three gates pass.
- Texture gate (HOG+LBP+stats): original 0.818, pixel-shuffled 0.823; fails the
  spatial gate and carries no evidential weight.
- ROI-crop inference: M1-M0 +0.0001 [-0.0046, 0.0048]; M2-M0 -0.0058
  [-0.0138, 0.0022]; M2-M1 -0.0059 [-0.0127, 0.0007]; all p_Holm=1.00.
  All 12 Protocol A/B pairs are TOST-equivalent at +/-0.03; MDE 0.012--0.031 (A)
  and 0.007--0.016 (B). Chance is rejected at the 1e-4 permutation floor.
- Claim: the null survives a feature map that is demonstrably sensitive to spatial
  structure, so it is not explained by a blind classifier. The oracle-localised
  crop keeps this from being a claim about a deployed detector.

## Files

Each script also writes a `D*_summary.json` with `status: post hoc / exploratory`.
D4 additionally writes `D4_e4_chance.csv` and `D4_e4_equivalence.csv`; D7 writes
`D7_selftest.json`, `D7_solver_reference.csv` and `D7_phase_rician.csv`; D7b writes
`D7b_lambda_tuning.csv`, `D7b_solver_reference.csv` and `D7b_summary.json`; D1c
writes `D1c_early_stopping.csv` and `D1c_summary.json`; F1 writes `F1_*` tables.
`make_fig3_extended.py` rebuilds Fig. 3 and writes `fig03_cases.csv`.

## V3 follow-ups (`V3_*.py`)

Designed in `scripts/followup/V3_DESIGN.md`, which was committed before the v3 run;
they are post hoc relative to the v2 primary results. All outputs use the `V3_`
prefix and none changes a frozen v2 file.

| Script | Purpose | Outputs |
| --- | --- | --- |
| `V3_recon.py --stage m2tune` | Re-tune M2 with `mu=1e-1`; tune M1 at R=12/16. | `V3_m2_tuning.csv`, `V3_highR_tuning.csv` |
| `V3_mu_extension.py` | Extend the M2 `mu` grid once more (C3 edge rule). | `V3_mu_extension.csv`, `V3_mu_extension_summary.json` |
| `V3_recon.py --stage wavelet` | Tune and evaluate wavelet-l1/FISTA. | `V3_wavelet*.csv/json` |
| `V3_recon.py --stage m2star` | Validation-selected stop `K*`, frozen then evaluated. | `V3_m2star*.csv/json` |
| `V3_recon.py --stage matched` | Matched-lambda ADMM/PDHG on all 79 slices. | `V3_matched*.csv/json` |
| `V3_recon.py --stage highR` | R=12/16 reconstructions. | `V3_highR_recon.csv` |
| `V3_classification.py` | E4 classifier at R=12/16 (Protocol A). | `V3_highR_classification*.csv/json` |
| `V3_segmentation.py` | Segmentation pilot with the pre-fixed gate. | `V3_segmentation_pilot.*` |
| `V3_quantum_diagnostics.py` | Stable rank, KTA, geometric difference. | `V3_quantum_diagnostics.*` |
| `V3_hhl_cost.py` | HHL proxy with preparation and readout charged. | `V3_hhl_cost.csv`, `V3_hhl_summary.json` |
| `V3_collect.py`, `V3_tables.py` | Roll-up and paper tables. | `V3_collected.json`, `v3_generated.tex` |
