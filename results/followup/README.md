# Follow-up analyses D1--D7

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
- Claim: the D1 mean hides a skewed distribution; the early IRLS iterates are the
  best ones, and both the 30- and 150-iteration endpoints are worse.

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
- At R=4, 25 dB on six slices: PSNR 30.53 (ADMM), 30.41 (PDHG), 30.77 (M2);
  SSIM 0.925, 0.924, 0.911. The independent solvers reproduce M2's fidelity
  (slightly lower PSNR, slightly higher SSIM because they do not smooth mu).
- Phase + Rician noise (M1 baseline): +0.46 dB with the matched mask, -0.52 dB
  when simulation and reconstruction masks differ; noiseless phase +0.94 dB.
- Claim: the independent solvers reproduce the fidelity trade-off; M2's small PSNR
  edge (0.24--0.37 dB) coexists with lower SSIM and should not be read as proof
  that the IRLS objective is better solved.

## Files

Each script also writes a `D*_summary.json` with `status: post hoc / exploratory`.
D4 additionally writes `D4_e4_chance.csv` and `D4_e4_equivalence.csv`; D7 writes
`D7_selftest.json`, `D7_solver_reference.csv` and `D7_phase_rician.csv`.
`make_fig3_extended.py` rebuilds Fig. 3 and writes `fig03_cases.csv`.
