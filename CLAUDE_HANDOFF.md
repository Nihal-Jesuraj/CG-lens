# CG Lens (ReconLens) review handoff

Review this repository against `PLAN_v4.md`, checking implementation, protocol, and the current `results/` artifacts. Do not infer scientific claims from synthetic runs. This handoff contains Cheng-data outputs; assess them against the source tables and audit files before drawing conclusions.

## Reproducibility and data

- Install the pinned direct dependencies with `python -m pip install -r requirements-core.txt`. `requirements-freeze.txt` is a broad local snapshot; machine-specific path entries were removed.
- Raw and processed MRI data are intentionally excluded from this archive. The README lists the Cheng dataset source and local verification commands.
- History before 2026-11-23 is unavailable. The earlier full pipeline run used source commit `e1cce40`; the full E8 experiment run used `af3da72`. The E8 H5 table and regenerated manifest were produced from commit `54a9642`. The repository is public at https://github.com/Nihal-Jesuraj/CG-lens; the primary results are commit `1045cbbc984d03f2952dd6830e922e0922a724b2`, tag `paper-v2` marks the final manuscript archive (including the post hoc analyses and F1), and `CG-lens-paper.bundle` is an incremental bundle to apply on top of public commit `8348883`.
- E6 and M11 remain excluded per PLAN_v4 Section 10. E11 is now included as a cost-model comparison (HHL depth proxy versus the CG work proxy); it claims no speedup and uses exact classical simulations only. E9 is an internal pre-registration recorded as tags `e9-prereg` and `e9-prereg-amendment-1`, not an independent registration.
- Seven post hoc sensitivity analyses (D1--D7) are in `scripts/followup/` and `results/followup/`; they are reported in the paper's Sensitivity Analyses subsection and are explicitly labelled exploratory.

## Method decisions to review

- PLAN_v4 §3 specifies dHash Hamming distance ≤6, cross-class removal, and near-duplicate grouping. The implementation uses dHash ≤6 to generate candidates and confirms them using min-max-scaled 128×128 dihedral RMSE ≤0.05, as a conservative amendment. The dHash-only rule would remove 1,162 slices (54.5%) and form a largest same-label group of 314 slices from 34 patients.
- The audit found 16,021 cross-label candidates among 42,440. A fixed-seed, 10,000-permutation patient-label null has mean 20,548.5, SD 286.5, and 95% range 19,823–20,949; the observed count falls below that range. Candidate counts alone do not establish duplication.
- SSIM evidence comes from two sets: the reproducible seeded 12-pair cross-label sample has max-SSIM range 0.4299–0.5728; the exhaustive set of all seven cross-label Hamming-0 pairs has range 0.4431–0.6158. See `results/dedup_audit_summary.json` and its source script.
- E4 tuning uses scikit-learn `SVC` for all folds (`config.TUNE_WITH_SKLEARN = True`). The QP audit covered 5 folds and agreed exactly in 3/5 and within one grid step in 4/5; fold 0 differed a lot and fold 4 differed by one grid step.
- The protocol B M0−M2 balanced-accuracy and macro-F1 intervals have lower bounds exactly 0.000. Treat these “not significant” labels as bootstrap boundary cases, not as a sharp distinction from neighboring “inconclusive” rows.
- E3 uses SNR 25 dB by default; `--snr inf` selects noise-free data. The NLCG test tolerance is 1e-7 because the function-value Armijo test cannot resolve 1e-9 in float64; review the test and comment.
- E8/H5 at R=4 and SNR=25 dB: PSNR and SSIM fall on finer-grid data for M0, M1, and M2; the ordering M2 > M1 >= M0 is unchanged. `results/tables/table_e8_crime.csv` reports patient-clustered paired differences and 95% bootstrap CIs.

## Where to look

- `results/manifest.json` lists and hashes included result files. `results/e1_examples.csv` is the Fig. 3 pixel table; `results/figures/fig03_examples.pdf` and `.png` are included when present.
- `results/e4_oof.csv` contains patient-disjoint out-of-fold predictions. Check its dataset identifiers and split provenance.
- `results/validation_summary.csv`, `results/e3_summary.csv`, and `results/e5_log.txt` expose solver validation, IRLS iteration-cap behavior, and E5 skips/timeouts.
- The README gives data counts and reproducible commands. The reported commit includes the code, result tables and figures; the raw Cheng files are also tracked but can be re-downloaded from figshare.

Please report prioritized correctness, methodology, reproducibility, and plan-compliance issues with file/line references. Distinguish blocking fixes from optional improvements, and state which conclusions need additional evidence. Do not modify files or call the project complete.
