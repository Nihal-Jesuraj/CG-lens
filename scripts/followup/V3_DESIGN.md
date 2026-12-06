# V3 design and claim-to-experiment matrix

Status: **v3 design, committed before any v3 run.** This is a new design for a
new manuscript revision (`paper-v3`). It is not a retroactive pre-registration of
the v2 primary results, and nothing here changes the frozen v2 files or the
`paper-v2` tag.

Evidence tiers used below:

- **Pre-declared (v3):** fixed in this file before the run.
- **Post hoc (v3):** a follow-up analysis designed after the v2 results were
  known, but run under the rules fixed here.
- **Exploratory:** descriptive only; no equivalence or confirmatory claim.

## Why v3 exists

The v2 manuscript is honest about its limits but its central reconstruction claim
is operating-point dependent. M2 is a 30-iteration, validation-tuned,
early-stopped method. D1c shows that shorter stops have higher PSNR at a fraction
of the cost, D7b shows that matched-lambda ADMM/PDHG beat the six-slice M2
comparison in PSNR and ROI-NMSE, and D2 shows that the frozen M2 mu grid clipped
at R = 2 and R = 4 at 25 dB. A reviewer can therefore ask whether "M2 improves
fidelity" is a claim about TV, about a budget, or about an under-tuned grid.

V3 tests the fair version of the claim: tuned TV, a validation-selected early
stop, a standard wavelet-l1 baseline, matched-lambda independent TV solvers, and
an explicit high-acceleration extension. It also adds one fine-detail utility
pilot and makes the quantum thread honest about power.

## Claim matrix

| ID | Claim to test | Experiment | Evidence tier | Primary output | Decision rule | Replaces / updates |
| --- | --- | --- | --- | --- | --- | --- |
| C1 | A validation-selected early-stopped TV method (M2*) is a defensible tuned-TV operating point. | Tune M2 on `recon_val` with mu including 1e-1; select K per (R, SNR) by mean validation PSNR; freeze K; evaluate all 79 `recon_eval` slices. | Pre-declared (v3) | `V3_m2_tuning.csv`, `V3_m2star.csv`, `V3_m2star_summary.json` | If K = 30 in a cell, M2* equals M2 there; report it. If K < 30, report the gain and the matvec ratio. | v2 D1c (evaluation-selected 3/5 only) |
| C2 | Wavelet-l1/FISTA is a fair standard baseline and may be competitive with TV. | Tune lambda on `recon_val` with the same masks and edge rule; evaluate all 79 slices; report PSNR, SSIM, ROI-NMSE, matvecs. | Pre-declared (v3) | `V3_wavelet.csv`, `V3_wavelet_summary.json` | If wavelet-l1 beats M2*, change the central claim; do not hide it. | New baseline; Lustig line |
| C3 | Adding mu = 1e-1 removes the frozen-grid clipping at R = 2 and R = 4, 25 dB. | Re-tune M2 on `recon_val` with mu in {1e-1, 1e-2, 1e-3, 1e-4}; edge rule on lambda. | Pre-declared (v3) | `V3_m2_tuning.csv` | Report selected mu; extend once more if 1e-1 is still an edge. | v2 D2 (validation only) |
| C4 | Matched-lambda ADMM/PDHG on all 79 slices confirm or refute the six-slice D7b ranking. | For each R at 25 dB, tune lambda per solver on `recon_val` with the M2 grid and edge rule; evaluate all 79 slices; report PSNR/SSIM/ROI-NMSE and cost. | Pre-declared (v3) | `V3_matched_tuning.csv`, `V3_matched_solvers.csv`, `V3_matched_summary.json` | If the ranking reverses on the full set, report the full set; six-slice D7b is not the headline. | v2 D7b (six slices) |
| C5 | The classification null may break at higher acceleration. | Extend R to 12 and 16 at 25 dB; tune M1/M2 on `recon_val`; reconstruct; run the E4 patient-disjoint classifier on original and reconstructed features. | Exploratory | `V3_highR_recon.csv`, `V3_highR_classification.csv`, `V3_highR_summary.json` | Report CIs and MDE; a point estimate is not a break. If the null persists, say so up to R = 16. | New; extends v2 R = 2-8 |
| C6 | A fine-detail segmentation task may expose fidelity loss that coarse classification misses. | Train a patient-disjoint segmenter on original images; apply it to M0/M1/M2* reconstructions; report Dice and 95% Hausdorff distance. Pilot first. | Exploratory | `V3_segmentation.csv`, `V3_segmentation_summary.json` | Go only if the segmenter is stable on original images under patient-disjoint validation; otherwise fall back to ROI-NMSE and state the limitation. | New; stronger than v2 E4 |
| C7 | E9 is underpowered and cannot support an equivalence claim. | Keep E9 on the same folds but state the MDE; add stable rank, kernel-target alignment and geometric difference vs RBF as diagnostics. | Post hoc (v3) | `V3_quantum_diagnostics.json` | No TOST/equivalence wording for E9. If diagnostics explain the null, say why; do not promote E9 to a powered comparison. | v2 E9 framing |
| C8 | The HHL cost gap survives charging state preparation and readout. | Extend the E11 proxy with explicit prep/readout terms and a constants-sensitivity table; cite the improved HHL variant. | Post hoc (v3) | `V3_hhl_cost.csv`, `V3_hhl_summary.json` | If the gap closes under plausible constants, report that; do not assume the gap. | v2 E11 |
| C9 | The v2 error audit is real and the paper can be shortened without losing evidence. | Check the benchmark numbers, noise-free SSIM sentence, cover date, CG iteration count and SMO tolerance; move Table VIII to an appendix; compress Section II/E8; add evidence tags. | Editorial | Updated `.tex`, `report/V3_ERROR_AUDIT.md` | Fix only verified errors; label the SMO tolerance as cosmetic if it is. | v2 presentation |

## M2* definition

For each `(R, SNR)` cell:

1. Tune `(lambda, mu)` on `recon_val` with the same edge rule as v2 and
   `mu in {1e-1, 1e-2, 1e-3, 1e-4}`.
2. For each `recon_val` slice, run the M2 IRLS trajectory to 30 outer iterations
   with `store_iterates=True`.
3. For each `K = 0..30`, compute mean PSNR over the validation slices.
4. Choose `K* = argmax mean PSNR`; tie-break toward the smaller K if the top two
   means are within 0.01 dB.
5. Freeze `K*` for the cell and evaluate `recon_eval` at exactly `K*`.

`K*` is selected on validation only. Evaluation slices are never used to choose
K. Fixed 3/5 and the 30-iteration endpoint remain as sensitivity rows.

## Wavelet-l1 definition

Use the existing orthonormal db4, three-level wavelet transform and FISTA in
`scripts/followup/D7_optional_solvers.py`. Tune lambda on `recon_val` over
`10^{-4}` to `10^{0}` in half-decade steps with the same edge rule. Threshold all
wavelet coefficients (the implementation's existing convention). Report
PSNR/SSIM/ROI-NMSE and the FISTA iteration count. A full-mask/no-noise smoke test
and an objective-decrease test are required before the paper uses it.

## Matched-lambda ADMM/PDHG definition

Use the anisotropic-TV ADMM and Chambolle-Pock implementations in
`scripts/followup/D7_optional_solvers.py`. For each R at 25 dB:

1. Tune lambda separately for each solver on all 30 `recon_val` slices with the
   frozen M2 lambda grid and the same edge rule.
2. Freeze lambda.
3. Evaluate all 79 `recon_eval` slices.
4. Report PSNR, SSIM, ROI-NMSE, outer iterations and wall time.

Noise-free cells are optional in the first pass and must be labelled exploratory
if run.

## R = 12 and R = 16

These are exploratory. Use the same masks, solvers and 25 dB noise model. Tune
M1 and M2 on `recon_val`; run M0/M1/M2* and wavelet-l1 on `recon_eval`. Then run
the E4 classifier on the same 150-patient pool and frozen folds. Report CIs and
MDE; do not claim a break from a point estimate. If the images are too aliased
for a meaningful classifier, report that as the result.

## Segmentation pilot

Use the existing tumor masks and a patient-disjoint split. The pilot is a small
2-D U-Net trained on original 128x128 images; if training is unstable, use a
classical intensity/threshold segmenter only as a descriptive fallback. The
primary pilot metric is Dice; secondary is 95% Hausdorff distance. Go/no-go:

- Go if original-image Dice is stable across held-out patients and the
  reconstruction ordering is not dominated by segmenter noise.
- No-go if the segmenter cannot reproduce the masks well enough to make
  reconstruction differences interpretable; then keep ROI-NMSE and say so.

## Quantum thread

E9 stays in the main text as a core section but is framed as underpowered and
inconclusive. No equivalence claim. Add:

- stable rank of the quantum and RBF kernel matrices;
- kernel-target alignment on training folds only;
- geometric difference between the quantum and RBF kernels.

E10/E11 stay in the main text but compact. The HHL proxy charges state
preparation and readout explicitly and includes a sensitivity table over
prefactors. X1-X11 and Table XVI move to the appendix.

## Not doing in v3

- Real fastMRI reconstruction.
- Automatic ROI localizer.
- QSVM on F1 ROI features.
- A powered quantum rerun on a new cohort.

These are future work; they need new data or a new model, not another analysis of
the same 150 patients.

## Outputs and provenance

All new files go under `results/followup/` with a `V3_` prefix. The v3 design
commit hash and timestamp are recorded in the paper and the final ledger. The
`paper-v2` tag is not moved. The final v3 tag is `paper-v3` on the final v3
commit, and the bundle SHA-256 is recorded in the final report.
