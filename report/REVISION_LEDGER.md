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
| Abstract length | 176 whitespace tokens (193 words with LaTeX markup expanded); both under the 200-word limit | `report/CG_Lens_Project_Report.tex` | text between `\begin{abstract}` and `\end{abstract}` |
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

## v3 post hoc analyses

The v3 design and claim-to-experiment matrix were committed in
`scripts/followup/V3_DESIGN.md` at `264ed425ae6ebcbe9d43df191e1054ceff978dcb`
(2026-12-06 12:32:54 +0530), before any v3 run. Everything in this section is
post hoc or exploratory; none replaces a pre-declared result.

| Claim | Value | Source |
| --- | --- | --- |
| M2 $\mu$ grid extension | $\mu=10^{-1}$ selected at $R=2,4$ (25 dB); validation PSNR $+0.389$, $+0.266$ dB | `results/followup/V3_m2_tuning_summary.json` |
| M2 $\mu$ edge extension (once more) | at fixed $\lambda=10^{-2}$, $\mu=10^{-0.5}$ and $10^{0}$ give 33.47/33.16 dB at $R=2$ and 29.67/29.34 dB at $R=4$, below 33.69/30.25 dB at $\mu=10^{-1}$; the optimum stays interior | `results/followup/V3_mu_extension.csv`, `V3_mu_extension_summary.json` |
| M2$^*$ validation-selected stop, 25 dB | $K^*=1,15,3,5,11,16$ at $R=2,4,6,8,12,16$ | `results/followup/V3_m2star_selection.csv` (`selected`, `K`) |
| M2$^*$ PSNR / SSIM / ROI-NMSE, 25 dB | 34.01/0.908/0.0030; 30.28/0.844/0.0067; 29.11/0.833/0.0092; 27.75/0.786/0.0129; 25.61/0.710/0.0225; 24.14/0.629/0.0340 | `results/followup/V3_m2star.csv` |
| M2$^*$ matvecs, 25 dB | 18.5, 155.9, 94.3, 177.3, 1251.9, 1862.7 at $R=2,4,6,8,12,16$ | `results/followup/V3_m2star.csv` (`matvecs`) |
| Wavelet-$\ell_1$ FISTA, 25 dB | PSNR 32.21/29.38/27.72/26.13/23.17/21.82; SSIM 0.904/0.863/0.793/0.699/0.490/0.385 | `results/followup/V3_wavelet_summary.json`, `V3_wavelet.csv` |
| Wavelet-$\ell_1$ matvecs | 800/720/608/607/781/800 at $R=2,4,6,8,12,16$ | `results/followup/V3_wavelet.csv` (`matvecs`) |
| Matched-$\lambda$ ADMM, 25 dB | PSNR 33.76/30.76/28.98/27.71; SSIM 0.892/0.852/0.825/0.776 at $R=2,4,6,8$ | `results/followup/V3_matched_solvers.csv` |
| Matched-$\lambda$ PDHG, 25 dB | PSNR 33.58/30.41/28.54/27.24; SSIM 0.884/0.843/0.813/0.780 at $R=2,4,6,8$ | `results/followup/V3_matched_solvers.csv` |
| Matched solver cost | ADMM 6.4/8.1/9.4/10.7 s per slice; PDHG 2.1--2.4 s | `results/followup/V3_matched_solvers.csv` (`wall_s`) |
| High-$R$ reconstruction, 25 dB | $R=12$: M0 22.39, M2$^*$ 25.61, wavelet 23.17 dB; $R=16$: 21.48, 24.14, 21.82 dB | `results/followup/V3_highR_recon.csv` |
| High-$R$ classification (Protocol A, RBF) | original 0.629; $R=12$ M0/M2$^*$/wavelet 0.662/0.649/0.654; $R=16$ 0.663/0.650/0.651; all paired intervals cover zero, MDE 0.075--0.119 | `results/followup/V3_highR_classification_summary.json` |
| Segmentation pilot gate | mean Dice 0.315 (SD 0.250), fold range 0.233, min 0.190, HD95 38.2 px; gate not passed | `results/followup/V3_segmentation_pilot.json` (`gate`) |
| Quantum kernel diagnostics | representative fold: ZZ/RBF stable rank 1.044/1.007, KTA 0.0201/0.0087, geometric difference 125.3; range 125--136 | `results/followup/V3_quantum_diagnostics.csv` |
| HHL cost with preparation and readout charged | total/CG ratio $6.6\times10^{3}$, $2.3\times10^{4}$, $6.2\times10^{5}$, $2.0\times10^{7}$, $1.3\times10^{3}$; unchanged order of magnitude | `results/followup/V3_hhl_cost.csv`, `V3_hhl_summary.json` |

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

- `results/manifest.json` hashes 201 result files. `results/env.json:git_commit` is
  `7bdadf10c54110b69a6376ff135a6b706181ca34`, the v3.1 results commit whose outputs
  were hashed when the manifest was last regenerated; the v3 design commit is
  `264ed425ae6ebcbe9d43df191e1054ceff978dcb` and is verified in git history. The
  primary results remain those of commit `1045cbbc984d03f2952dd6830e922e0922a724b2`;
  the post hoc analyses above were added in the revision commits. The current
  manuscript commit is the one tagged `paper-v3.2`; `paper-v3.1` and `paper-v3` are
  retained for provenance. The bundle SHA-256 is recorded in `report/V3_RELEASE.md`.
  A commit cannot record its own hash, so the digest is recorded at `HEAD`.
- The primary numbers were produced with NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3;
  the post hoc analyses were rerun with NumPy 2.5.4, SciPy 1.18.1, pandas 3.0.6.
  Re-execution is not guaranteed to be bit-identical.
- E9 plan tags: `e9-prereg` at `f9da241` (2026-11-28 14:38 +0530) and `e9-prereg-amendment-1` at `a362a38` (2026-11-29 11:36 +0530); the primary result file is timestamped 2026-11-29 11:37 +0530. The original plan precedes it by about 21 h; the amendment precedes it by 44 s, so the amendment timing is effectively contemporaneous and is not independent evidence.

## V4 corrections and extensions (post-v3.2)

All values are post hoc relative to v2 and exploratory unless stated. The V4
design was committed at `fb8abab` before these runs; `paper-v2` is unchanged.

| Claim | Value | Source |
| --- | --- | --- |
| M2* corrected validation stop (25 dB) | `K = 1/2/3/5/11/16` at `R = 2/4/6/8/12/16`; only R = 4 changes (15 → 2) | `results/followup/V4_kstar_robustness.json` (`full_K`, `frozen_K`) |
| R = 4 corrected K gain | +0.060 dB on `recon_val`; +0.069 dB on `recon_eval` (30.28 → 30.35 dB) | `V4_kstar_robustness.json` (`corrected_minus_frozen_psnr`), `V4_m2star_corrected.csv` |
| K* patient-bootstrap / LOPO stability | R ≤ 8 selects the corrected K; R = 12 bootstrap 95% range 10–12, R = 16 15–19; max regret 0.024 dB | `V4_kstar_robustness.json` (`boot_*`, `lopo_*`) |
| R = 4 M2* vs ADMM PSNR | +0.404 dB for ADMM, 95% CI [0.330, 0.477], Holm p = 2.5e-10 | `V4_recon_inference.csv` (`mean_diff`, `ci_lo`, `ci_hi`, `p_holm`) |
| R = 4 M2* vs PDHG PSNR | +0.049 dB for PDHG, CI [−0.039, 0.133], p = 0.22 (not significant) | `V4_recon_inference.csv` |
| R = 4 M2* vs ADMM ROI-NMSE | +9.8e-5, CI [−1.9e-4, 4.1e-4], p = 0.91 (not significant) | `V4_recon_inference.csv` |
| R = 4 M2* vs PDHG ROI-NMSE | −4.7e-4 for M2*, CI [−7.9e-4, −1.5e-4], p = 0.012 | `V4_recon_inference.csv` |
| Joint λ–μ grid at R = 2/4 | same (λ, μ) = (0.01, 0.1) as the sequential rule; gain 0.000 dB | `V3_joint_summary.json` |
| Quantum diagnostics, 15 fold-runs | ZZ stable rank 1.02–1.19, RBF 1.17–1.24; ZZ KTA 0.011–0.020, RBF 0.022–0.030; geometric difference 404–788 | `V3_quantum_diagnostics.json` (`aggregate_15`) |
| Jacobi-PCG baseline | at most 2.96× fewer iterations at matched 1e-6 (399 → 135 at μ = 1e-4) | `V3_hhl_pcg.csv` |
| HHL vs matched CG/PCG | ≥ 1.4e4× matched CG, ≥ 1.5e4× PCG at ε = 1e-6; ε/κ sweep spans 4.4 to 6.3e11 | `V3_hhl_summary.json` (`sensitivity`) |
| E4 vs F1 TOST counts | E4: 10/12 equivalent (exceptions M0–M2 p = 0.057, M1–M2 p = 0.062); F1: 12/12 | `D4_e4_equivalence.csv`, `F1_equivalence_roi32.csv` |
| High-R matched solvers (R = 12/16, 79 slices) | R = 12: ADMM 25.52, PDHG 25.43 vs M2* 25.61 dB; R = 16: 24.10, 24.04 vs 24.14 dB; matched λ = 0.01 on validation in both cells | `V3_matched_highR_summary.json`, `V3_matched_highR_solvers.csv` |
| High-R paired inference | R = 12 M2*−ADMM +0.097 dB (CI [0.070,0.126], p = 2.3e-9), M2*−PDHG +0.186 (p < 1e-10); R = 16 +0.046 (p = 1.2e-7) and +0.107 (p < 1e-10); SSIM favours the solvers by 0.013/0.006 (p < 1e-8); R = 16 ROI differences p = 0.11 | `V4_recon_inference.csv` (R = 12/16 rows) |
| High-R solver cost | ADMM 14.7/14.9 s per slice, PDHG 1.7 s, M2* 0.63/0.94 s at R = 12/16 | `V3_matched_highR_solvers.csv` (`wall_s`) |

## V4.1 joint selection (post-v4)

The v4 rule padded `K` but held `mu` fixed. The v4.1 rule selects `lambda`,
`mu` and `K` jointly on a padded mean over all 30 `recon_val` slices, with the
rule committed at `4a61ec3` (`V4_1_DESIGN.md`) before the grid run. It
**supersedes** the v4 rows above where the operating point changes; the v4 rows
are retained as provenance.

| Claim | Value | Source |
| --- | --- | --- |
| Joint operating points, 25 dB | `(lambda, mu, K)` = (0.01, 0.001, 1), (0.01, 0.01, 2), (0.01, 0.01, 3), (0.01, 0.001, 5), (0.01, 0.001, 11), (0.01, 0.001, 16) at `R = 2/4/6/8/12/16` | `V4_1_summary.json` (`summary`) |
| Joint point evaluation PSNR | 34.36, 30.88, 29.07, 27.68, 25.40, 23.86 dB on validation; 34.44, 30.90, 29.08, 27.78, 25.61, 24.14 dB on evaluation | `V4_1_operating_points.csv` |
| R = 4 padded validation mean | 30.88 dB at mu = 0.01 vs 30.32 dB at mu = 0.1; the v3 mu = 0.1 selection was an available-case-mean artefact | `V4_1_joint_grid.csv` |
| R = 4 M2* vs ADMM, three points | v3 (mu 0.1, K 15) 30.28 dB, ADMM +0.48; v4 (mu 0.1, K 2) 30.35 dB, ADMM +0.40; v4.1 joint 30.90 dB, M2* +0.15 [0.09, 0.22], Holm p = 6.3e-5 | `V4_1_operating_points.csv`, `V4_1_inference.csv` |
| R = 2/6/8/12/16 M2* − ADMM | +0.69, +0.11, +0.07, +0.10, +0.05 dB at the joint point (all positive; R = 2/6/8 also have positive lower CI bounds) | `V4_1_inference.csv` |
| K* bootstrap and LOPO at the joint cell | R = 2/4/6/8 select K = 1/2/3/5 in every bootstrap draw and every leave-one-patient-out fit; R = 12 95% range K = 10–12, R = 16 15–19; max regret 0.054 dB | `V4_1_kstar_bootstrap.json` |
| F1 high-R, gate-passing ROI crop | R = 12: M2−M0 −0.005 [−0.020, 0.009], Holm p = 1.00, 5/6 TOST-equivalent; R = 16: +0.024 [−0.000, 0.049], p = 0.74, 0/6 equivalent (MDE 0.059–0.070) | `F1_highR_summary.json`, `F1_highR_equivalence_roi32_R12/R16.csv` |
| F1 high-R, texture (gate failed) | R = 12: +0.079; R = 16: +0.050; no Holm-significant pair | `F1_highR_summary.json` |

**Superseded v4 row:** "Joint λ–μ grid at R = 2/4 selects (0.01, 0.1)" applied a
42-cell grid at fixed `K` and an available-case mean. The v4.1 grid is
`7 x 6 x 31` on a padded mean and selects `mu = 0.01` at `R = 4`.

