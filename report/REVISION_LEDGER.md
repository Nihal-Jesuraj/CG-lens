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

## Post hoc sensitivity analyses (D1--D7 and F1)

All values below were produced after the primary results were known. None replaces a
pre-declared number.

| Claim | Value | Source |
| --- | --- | --- |
| D1: converged M2 at 25 dB, change in median PSNR | $-0.020$ to $-0.037$ dB; worst slice $-0.15$ dB | `results/followup/D1_peak_summary.json` (`d_psnr_median`, `d_psnr_min`) |
| D1: slices converged at 25 dB | 1/79 at $R=2$; 0/79 at $R=4,6,8$ | `results/followup/D1_summary.json` (`converged_rate`, `n`) |
| D1/D1b: peak iteration at 25 dB | 100% of slices peak before iteration 30; median 1--5, p90 at most 8 | `results/followup/D1_peak_summary.json` (`frac_peak_before_30`, `peak_iter_median`, `peak_iter_p90`) |
| D1/D1b: peak-to-endpoint PSNR drop | 1.1--2.6 dB | `results/followup/D1_peak_summary.json` (`peak_to_final_drop_max`) |
| D1c: M2 stopped at 3/5 outer iterations, $R=4$, 25 dB | PSNR $+0.79/+0.57$ dB and SSIM $+0.001/+0.002$ versus 30 iterations; 99/157 versus 657 matvecs | `results/followup/D1c_summary.json` (`d_psnr_vs_frozen`, `d_ssim_vs_frozen`, `matvecs_mean`) |
| D1c: M2 stopped at 3/5 iterations, all $R$ | PSNR gain $+0.75/+0.50$ ($R=2$), $+0.53/+0.45$ ($R=6$), $+0.14/+0.26$ ($R=8$) dB | `results/followup/D1c_summary.json` (`d_psnr_vs_frozen`); `results/followup/D1c_early_stopping.csv` |
| D1: PSNR curve for slice 15, $R=4$, 25 dB | peak 31.50 dB at outer iteration 2; 30.49 dB at iteration 150 | `results/followup/D1_psnr_curve.csv` (`outer_iter`, `psnr`) |
| D1: noise-free change in mean PSNR | $-0.35$ to $-1.52$ dB across $R$ | `results/followup/D1_summary.json` (`d_psnr_mean` at `snr=inf`) |
| D2: validation PSNR gain with $\mu=10^{-1}$ | +0.389 dB at $R=2$, +0.266 dB at $R=4$ (25 dB) | `results/followup/D2_summary.json`, `D2_tuning_mu_extended.csv` |
| D3: M1 PSNR change at $\mathrm{rtol}=10^{-10}$ | at most 0.075 dB; at most $2\times10^{-5}$ dB at 25 dB for $R=2$--6, 0.073 dB at $R=8$ | `results/followup/D3_summary.json` (`d_psnr`) |
| D3: M1 matvecs | 2 (loose, noise-free) to 19--52 | `results/followup/D3_summary.json` (`matvecs_loose`, `matvecs_tight`) |
| D5: baseline and degradation balanced accuracy | E4 baseline 0.629; blur 0.629$\to$0.656; noise 0.629$\to$0.643 at 5 dB; neither monotone | `results/followup/D5_positive_control.csv` (`balanced_accuracy`, `control=degradation`) |
| D5: structure/chance controls | pixel-shuffled 0.609; pure noise 0.529; permuted labels 0.529 | `results/followup/D5_positive_control.csv` (`balanced_accuracy`, `control=structure/chance`) |
| D5: baseline reproduces E4 | 0.629117 vs 0.629117 | `results/followup/D5_summary.json` (`baseline_reproduces_e4`) |
| D6: patient-disjoint vs slice-level balanced accuracy | 0.629 vs 0.716 (+0.087) | `results/followup/D6_leakage_demo.csv` |
| D7b: independent TV solvers with matched $\lambda$, $R=4$, 25 dB ($n=6$) | PSNR 31.59 (ADMM, $\lambda=3.16\times10^{-4}$), 31.29 (PDHG, $\lambda=10^{-4}$), 30.77 (M2) dB; SSIM 0.853, 0.850, 0.911; ROI-NMSE 0.00407, 0.00424, 0.00467 | `results/followup/D7b_solver_reference.csv`, `D7b_summary.json` |
| D7b: $\lambda$ tuned on 30 `recon_val` slices | best validation PSNR 30.644 (ADMM), 30.303 (PDHG) dB | `results/followup/D7b_lambda_tuning.csv` (`psnr`) |
| D7: phase/Rician variants | +0.46 dB matched mask, $-0.52$ dB mismatched mask, +0.94 dB phase-noiseless | `results/followup/D7_phase_rician.csv` (`d_psnr`) |
| D7: self-tests | all pass | `results/followup/D7_selftest.json` |

## F1: spatially sensitive classifier (post hoc)

F1 was designed in `scripts/followup/F1_DESIGN.md` and committed at
`72be8f5e042fecc0601228e50c12cbb1cb0e5b47` on 2026-12-05 13:39:11 +0530, before the
experiment was run. It is post hoc and not pre-registered.

| Claim | Value | Source |
| --- | --- | --- |
| F1 ROI-crop gate (original images, Protocol A, RBF) | original 0.911; pixel-shuffled 0.641; blur $\sigma=2$ 0.904; $\sigma=4$ 0.838; all three gates pass | `results/followup/F1_gate.csv` (`orig_ba`, `pixel_shuffle_ba`, `blur_sigma2_ba`, `blur_sigma4_ba`, `pass`) |
| F1 shuffle and blur differences | shuffle $-0.270$ [$-0.327$, $-0.213$]; blur $\sigma=2$ $-0.008$ [$-0.022$, $0.006$]; $\sigma=4$ $-0.073$ [$-0.108$, $-0.042$] | `results/followup/F1_summary.json` (`gate.shuffle_minus_orig`, `blur2_minus_orig`, `blur4_minus_orig`) |
| F1 texture gate | original 0.818; pixel-shuffled 0.823; fails the spatial gate | `results/followup/F1_gate.csv`; `F1_summary.json` (`gate_passed=["roi32"]`) |
| F1 ROI-crop Protocol A fold means | original 0.911; M0 0.913; M1 0.913; M2 0.908 | `results/followup/F1_fold_metrics_roi32.csv` (`balanced_accuracy`, `protocol=A`, `model=rbf`) |
| F1 primary comparisons (Protocol A, BA) | M1$-$M0 $+0.0001$ [$-0.0046$, $0.0048$]; M2$-$M0 $-0.0058$ [$-0.0138$, $0.0022$]; M2$-$M1 $-0.0059$ [$-0.0127$, $0.0007$]; $p_{\mathrm{Holm}}=1.00$ for all | `results/followup/F1_primary_roi32.csv` (`mean_diff_folds`, `ci_lo`, `ci_hi`, `p_holm`) |
| F1 TOST and MDE | all 12 Protocol A/B pairs equivalent at $\pm0.03$; MDE 0.012--0.031 (A), 0.007--0.016 (B) | `results/followup/F1_equivalence_roi32.csv` (`p_tost`, `equivalent`, `mde`) |
| F1 chance test | $p<10^{-4}$ (10,000-permutation floor) in every condition and protocol | `results/followup/F1_chance_roi32.csv` (`p_perm_two_sided`) |
| F1 texture exploratory comparison | M2$-$M0 $+0.0299$ [0.0076, 0.0528], $p_{\mathrm{Holm}}=0.64$; gate-failed, no evidential weight | `results/followup/F1_primary_texture.csv` |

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

- `results/manifest.json` hashes 164 result files and records the F1 design commit
  `72be8f5e042fecc0601228e50c12cbb1cb0e5b47` in `results/env.json`, because the
  manifest was last regenerated before the final commit. The primary results remain
  those of commit `1045cbbc984d03f2952dd6830e922e0922a724b2`; the post hoc analyses
  above were added in the revision commits. The final manuscript commit is the one
  tagged `paper-v2`; the bundle SHA-256 is in the final release report and the tag
  annotation. A commit cannot record its own hash, so `results/env.json` names the
  F1 design commit that HEAD pointed to when the manifest was regenerated.
- The primary numbers were produced with NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3;
  the post hoc analyses were rerun with NumPy 2.5.4, SciPy 1.18.1, pandas 3.0.6.
  Re-execution is not guaranteed to be bit-identical.
- E9 plan tags: `e9-prereg` at `f9da241` (2026-11-28 14:38 +0530) and `e9-prereg-amendment-1` at `a362a38` (2026-11-29 11:36 +0530); the primary result file is timestamped 2026-11-29 11:37 +0530. The original plan precedes it by about 21 h; the amendment precedes it by 44 s, so the amendment timing is effectively contemporaneous and is not independent evidence.
