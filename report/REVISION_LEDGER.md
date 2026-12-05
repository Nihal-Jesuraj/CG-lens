# Revision ledger: changed or newly reported numbers and their sources

This file records every number that was added or changed in the current revision and
the `results/` file and column that supports it. Files under `results/followup/` are
**post hoc / exploratory**; they are labelled as such in the paper and in
`results/followup/README.md`. Frozen primary results were not recomputed, except for
the explicitly labelled sensitivity analyses.

## Corrected claims

| Claim in the paper | Value | Source | Selection |
| --- | --- | --- | --- |
| QP vs libsvm dual objective | $1.8\times10^{-7}$ | `results/tables/table_validation.csv` | row `SVM_QP dual objective vs SVC (relative)` (1.762e-7, rounded) |
| SMO vs libsvm dual objective | $3.8\times10^{-8}$ | `results/tables/table_validation.csv` | row `SVM_SMO dual objective vs SVC (relative)` (3.755e-8, rounded) |
| Abstract length | 250 words | `report/CG_Lens_Project_Report.tex` | text between `\begin{abstract}` and `\end{abstract}` |
| E4 chance test | $p<10^{-4}$ in all 8 primary condition/protocol cells | `results/followup/D4_e4_chance.csv` | `p_value` |
| E4 TOST, Protocol A exceptions | $p=0.057$ (M0--M2), $p=0.062$ (M1--M2) | `results/followup/D4_e4_equivalence.csv` | `p_tost`, rows `protocol=A` |
| E4 TOST, other pairs equivalent | 6/6 Protocol B, 4/6 Protocol A | `results/followup/D4_e4_equivalence.csv` | `tost_equivalent` |
| E4 minimum detectable difference | 0.013--0.049 | `results/followup/D4_e4_equivalence.csv` | `mde` |
| M2 operator condition number | 32.5 | `results/e2a2_cg.csv` | `kappa_est` (first row) |
| PCA components retained | median 144, mean 142 | `results/e4_fold_metrics.csv` | `k_pca` |
| Fig. 8 paired differences and CIs | see figure | `results/followup/fig09_paired_diff.csv` | `mean_diff`, `ci_lo`, `ci_hi` |
| Fig. 3 R=8 row and R=2 failure case | see figure | `results/followup/fig03_cases.csv` | `case`, `psnr`, `ssim`, `roi_nmse` |

## Post hoc sensitivity analyses (D1--D7)

All values below were produced after the primary results were known. None replaces a
pre-declared number.

| Claim | Value | Source |
| --- | --- | --- |
| D1: converged M2 at 25 dB, change in mean PSNR | $-0.025$ to $-0.042$ dB | `results/followup/D1_summary.json` (`d_psnr_mean` at `snr=25`) |
| D1: slices converged at 25 dB | 1/79 at $R=2$; 0/79 at $R=4,6,8$ | `results/followup/D1_summary.json` (`converged_rate`, `n`) |
| D1: PSNR curve for slice 15, $R=4$, 25 dB | peak 31.50 dB at outer iteration 2; 30.49 dB at iteration 150 | `results/followup/D1_psnr_curve.csv` (`outer_iter`, `psnr`) |
| D1: noise-free change in mean PSNR | $-0.35$ to $-1.52$ dB across $R$ | `results/followup/D1_summary.json` (`d_psnr_mean` at `snr=inf`) |
| D2: validation PSNR gain with $\mu=10^{-1}$ | +0.389 dB at $R=2$, +0.266 dB at $R=4$ (25 dB) | `results/followup/D2_summary.json`, `D2_tuning_mu_extended.csv` |
| D3: M1 PSNR change at $\mathrm{rtol}=10^{-10}$ | at most 0.075 dB; at most $2\times10^{-5}$ dB at 25 dB | `results/followup/D3_summary.json` (`d_psnr`) |
| D3: M1 matvecs | 2 (loose, noise-free) to 19--52 | `results/followup/D3_summary.json` (`matvecs_loose`, `matvecs_tight`) |
| D5: additive-noise balanced accuracy | 0.730 at clean, 0.605 at 5 dB (monotone) | `results/followup/D5_positive_control.csv` (`balanced_accuracy`) |
| D5: blur balanced accuracy | 0.730 at $\sigma=0$ to 0.710 at $\sigma=4$ (non-monotone) | `results/followup/D5_positive_control.csv` (`balanced_accuracy`) |
| D6: patient-disjoint vs slice-level balanced accuracy | 0.730 vs 0.810 (+0.080) | `results/followup/D6_leakage_demo.csv` |
| D7: independent TV solvers, $R=4$, 25 dB | PSNR 30.53 (ADMM), 30.41 (PDHG), 30.77 (M2) dB; SSIM 0.925, 0.924, 0.911 | `results/followup/D7_solver_reference.csv` |
| D7: phase/Rician variants | +0.46 dB matched mask, $-0.52$ dB mismatched mask, +0.94 dB phase-noiseless | `results/followup/D7_phase_rician.csv` (`d_psnr`) |
| D7: self-tests | all pass | `results/followup/D7_selftest.json` |

## Frozen values confirmed unchanged

| Quantity | Value | Source |
| --- | --- | --- |
| E8 inverse-crime paired differences (PSNR, M0/M1/M2) | $-1.376$ / $-1.312$ / $-1.590$ dB | `results/tables/table_e8_crime.csv` |
| E4 RBF balanced-accuracy range | 0.623--0.644 | `results/e4_summary.csv` (`model=rbf`) |
| E4 pre-declared family, Holm-adjusted $p$ | 24 comparisons, $p=1.0$ for the null comparisons | `results/e4_primary.csv` |
| E9 MDEs | 0.119--0.147 at $\alpha=0.05$; 0.147--0.182 at $\alpha=0.05/4$ | `results/E9_primary.json` (`primary_family.tests[*].mde_alpha_0_05`, `mde_alpha_0_0125`) |
| E10 postselection probabilities | 0.995/0.984/0.970/0.951 at $R=2/4/6/8$ | `results/E10_qft.json` (`postselection[*].success_prob_mean`) |
| E11 HHL/CG ratios | $6.6\times10^3$, $2.3\times10^4$, $6.2\times10^5$, $2.0\times10^7$, $1.2\times10^3$ | `results/E11_cost.csv` (`hhl_over_cg`) |

## Provenance notes

- `results/manifest.json` hashes 145 result files and records the source commit
  `1045cbbc984d03f2952dd6830e922e0922a724b2` in `results/env.json`.
- The primary numbers were produced with NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3;
  the post hoc analyses were rerun with NumPy 2.5.4, SciPy 1.18.1, pandas 3.0.6.
  Re-execution is not guaranteed to be bit-identical.
- E9 plan tags: `e9-prereg` at `f9da241`, `e9-prereg-amendment-1` at `a362a38`.
