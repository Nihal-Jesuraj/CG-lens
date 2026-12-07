# V4 revision design (post-v3.2)

Status: **design committed before any V4 run.** This batch implements the
remaining-improvements review of `paper-v3.2`. It adds no new patients, no new
dataset and no new confirmatory family. Every analysis below is **post hoc
relative to v2** and, unless stated otherwise, **exploratory**; the v3.2 claim
matrix remains the source of truth for existing numbers.

The purpose is narrow: close four caveats that a referee can see without new
data (no inference on the v3 comparisons, matched solvers missing at R = 12/16,
a sequential rather than joint λ–μ grid, one-fold quantum diagnostics), and
convert the manuscript from a course report to the IEEE Access template.

## Claim matrix

| ID | Question | Experiment | Tier | Decision rule | Output |
| --- | --- | --- | --- | --- | --- |
| D1 | Are the v3 reconstruction differences distinguishable from zero once slices are clustered by patient? | Patient-level paired differences for every method pair, plain percentile bootstrap (B = 10 000), Wilcoxon signed-rank, Holm within each (R, metric) family. | Post hoc (v4) | Report a difference as significant only if Holm p < 0.05 **and** the 95 % CI excludes 0; otherwise call it inconclusive. If the R = 4 ADMM advantage is not significant, replace "beats" with "has a higher point estimate". | `V4_recon_inference.csv`, `V4_recon_inference.json` |
| D2 | Do matched-λ ADMM/PDHG still lose to M2* at R = 12/16? | Tune each solver's λ on `recon_val` with the M2 grid and edge rule at R = 12/16, 25 dB; evaluate all 79 slices. | Exploratory | If a solver beats M2* by more than the D1 interval, rewrite the high-R claim; otherwise report that TV-solver ranking is unchanged. | `V3_matched_highR_solvers.csv`, `V3_matched_highR_summary.json` |
| D3 | Is the selected μ = 10⁻¹ an artefact of holding λ fixed? | Joint λ–μ grid on `recon_val` at R = 2/4, 25 dB: λ ∈ 7 frozen values (with the edge rule) × μ ∈ {10⁻⁴, 10⁻³, 10⁻², 10⁻¹, 10⁻⁰·⁵, 10⁰}. | Exploratory | Report the joint argmax and the PSNR loss of the sequential choice. If the joint choice differs, the text must say the sequential grid was not jointly optimal. | `V3_joint_tuning.csv`, `V3_joint_summary.json` |
| D4 | Is K* stable to patient resampling? | Save the per-slice validation PSNR trajectory at every K for all six 25 dB cells; bootstrap patients (B = 2 000) and leave one patient out; recompute K* each time. | Exploratory | Report the K* distribution, the modal K*, and the PSNR regret of the full-sample K*. No new operating point is adopted; the frozen K* stays. | `V3_m2star_val_curves.csv`, `V4_kstar_robustness.json` |
| D5 | Do the quantum diagnostics depend on the representative fold? | Repeat stable rank, KTA and geometric difference on all 15 fold-runs × 4 levels, reusing the E9 tuning. | Post hoc (v4) | Aggregate mean ± SD across folds. E9 remains underpowered; no equivalence or advantage claim. | `V3_quantum_diagnostics.csv` (15-fold), `V3_quantum_diagnostics.json` |
| D6 | Does the HHL gap survive a stronger classical baseline and a precision sweep? | Measure Jacobi-preconditioned CG iterations on the same 32×32 operators; add ε ∈ {10⁻³, 10⁻⁶, 10⁻⁹} and κ ∈ {0.1×, 1×, 10×} sensitivity. Keep the measured wavelet-FISTA matvecs as the TV iterative reference. | Post hoc (v4) | If the gap closes under any cell, say so. The headline remains a gate-count proxy, not a runtime. | `V3_hhl_cost.csv`, `V3_hhl_summary.json` |
| D7 | Can the manuscript be an IEEE Access submission rather than a course report? | Convert to `ieeeaccess.cls`; remove course footer, roll numbers, course date and report wording; add corresponding author, e-mail, biographies, COI; move listings out of appendices; use vector PDF line art; fix the 10/12 vs 12/12 equivalence sentence and the M1 high-R collapse. | Editorial | No number changes. Template compiles; PDF and DOCX rebuilt; tests and table check pass. | `report/CG_Lens_Project_Report.{tex,pdf,docx}` |

## Inference details (D1)

The unit of inference is the **patient**, not the slice. For each metric and
method pair, average the metric over that patient's `recon_eval` slices, form
the paired difference, and resample patients with replacement. This mirrors the
v2 E1 procedure so the two revisions are directly comparable. The 79 slices
come from 40 patients; the effective sample size is 40, and the paper must say
so.

The v3 comparison table is descriptive until D1 finishes. No sentence in the
paper may call ADMM "better" at R = 4 on PSNR alone; it may say "higher mean
PSNR" and then report the interval.

## Multiple comparisons

D1 uses two families per acceleration and metric:

- 25 dB, R ∈ {2, 4, 6, 8}: five comparisons against M2* (M0, M1, ADMM, PDHG,
  wavelet), Holm within each (R, metric).
- 25 dB, R ∈ {12, 16}: five comparisons against M2* (M0, M1, ADMM, PDHG,
  wavelet), Holm within each (R, metric).

PSNR and ROI-NMSE are reported for every family; SSIM is descriptive. The
families are exploratory. They do not join the v2 pre-declared family and must
not be described as confirmatory.

## What this batch does not do

- No new patients, scanners or raw k-space; no fastMRI.
- No powered quantum rerun and no TOST/equivalence claim.
- No change to the frozen v2 primary numbers or the `paper-v2` tag.
- No promotion of the segmentation pilot; it remains a no-go.
- No claim that the 150-patient cohort supports clinical utility.

## Provenance

This file is committed before the V4 scripts run. If a run changes a claim, the
change is recorded in `report/REVISION_LEDGER.md` and `report/V3_CLAIM_MATRIX.md`
rather than silently editing v3.2 numbers.
