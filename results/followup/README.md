# Follow-up analyses D1--D7

These analyses were run **after** the primary results were known. They are post hoc /
exploratory and do not change any frozen table or `results/hyperparams.json`. The paper
labels them as sensitivity analyses and cites the files below.

## D1 -- M2 outer-iteration budget (`D1_converged_m2.py`)

Re-solved all 79 evaluation slices at 25 dB and noise-free with a 150-outer budget
(five times the committed cap) and inner tolerance 1e-8.

- At 25 dB, none of the R=4/6/8 slices converged and only 1/79 converged at R=2;
  PSNR nevertheless changed by only -0.025 to -0.042 dB.
- Noise-free slices did converge (100% at R=2--6), but PSNR fell by 0.35--1.52 dB:
  the converged TV solution over-smooths relative to the 30-iteration iterate.
- The R=4, 25 dB PSNR curve peaks at outer iteration 2 (31.50 dB) and ends at
  30.49 dB after 150 iterations, so early stopping is not hurting PSNR.
- Claim: M2 is not converged TV even at five times the cap, but the cap is not the
  reason for its fidelity; a longer solve does not improve PSNR.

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

Real slice label (1 vs 2) with deliberate image degradation, same 5x3 CV.

- Additive noise lowers BA monotonically from 0.730 (clean) to 0.605 at 5 dB.
- Gaussian blur lowers BA only from 0.730 to 0.710 and is non-monotone.
- Claim: the pipeline detects strong signal loss, so the E4 null is not a broken
  feature/classifier chain; blur is a weak degradation for these features.

## D6 -- patient leakage (`D6_leakage_demo.py`)

Same features and classifier, patient-disjoint versus slice-level CV.

- Patient-disjoint BA = 0.730; slice-level BA = 0.810; inflation = +0.080.
- Claim: random slice splits overstate balanced accuracy by about 0.08 on this
  cohort, which is why the paper uses patient-disjoint folds.

## D7 -- independent TV solvers and phase/Rician (`D7_optional_solvers.py`)

ADMM and Chambolle--Pock for anisotropic TV, plus complex phase/Rician simulation.

- Self-tests pass: both solvers match a SLSQP reference objective to 6e-15, the
  constant fixed point to 6e-16, the noiseless phase magnitude to 1e-15, and the
  wavelet FISTA zero-lambda case to 4e-16.
- At R=4, 25 dB on six slices: PSNR 30.53 (ADMM), 30.41 (PDHG), 30.77 (M2);
  SSIM 0.925, 0.924, 0.911. The independent solvers reproduce M2's fidelity
  (slightly lower PSNR, slightly higher SSIM because they do not smooth mu).
- Phase + Rician noise (M1 baseline): +0.46 dB with the matched mask, -0.52 dB
  when simulation and reconstruction masks differ; noiseless phase +0.94 dB.
- Claim: M2's advantage is not an IRLS artifact, and the matched-model numbers are
  optimistic by about half a dB under phase/Rician noise.

## Files

Each script also writes a `D*_summary.json` with `status: post hoc / exploratory`.
D4 additionally writes `D4_e4_chance.csv` and `D4_e4_equivalence.csv`; D7 writes
`D7_selftest.json`, `D7_solver_reference.csv` and `D7_phase_rician.csv`.
`make_fig3_extended.py` rebuilds Fig. 3 and writes `fig03_cases.csv`.
