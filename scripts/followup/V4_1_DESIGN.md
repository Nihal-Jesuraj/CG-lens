# V4.1 design: joint (lambda, mu, K) selection for M2*

Status: **design committed before the v4.1 grid was run.** This file fixes the
rule used by `scripts/followup/V4_1_joint_selection.py`. The grid was not
executed until this file was committed. The result is still **post hoc**:
the v3 evaluation numbers and the v3.2/v4 operating point were already known
when the rule was written. The rule uses `recon_val` only for every selection
decision; no `recon_eval` value enters the grid, the tie-break or the choice of
cell.

This is a correction of two defects in the v3 M2* procedure:

1. v3 selected `(lambda, mu)` at the 30-iteration endpoint, then selected the
   stop `K` afterwards. A point that is best at `K = 30` need not be best at its
   own peak, so the `mu = 10^-1` choice was partly an endpoint artefact.
2. v3 averaged PSNR at each `K` over only the slices that happened to run that
   far. Late `K` values were estimated on a shrinking, easier subset. v4
   replaced that with a padded mean but changed only `K`, not `mu`.

The v4.1 rule selects `lambda`, `mu` and `K` together on validation, so every
cell uses the same criterion.

## Fixed selection rule

Cell: 25 dB, `R` in `{2, 4, 6, 8, 12, 16}`. The unit is the 30 `recon_val`
slices, clustered by patient; no evaluation slice is read.

Grid:

- `lambda` in `config.M2_LAMBDAS` = `10^{-4}, 10^{-3.5}, ..., 10^{-1}`
  (7 values). No edge extension is performed in this rule; if a selected
  `lambda` lies on the boundary, that is reported and the result is called
  boundary-limited.
- `mu` in `{10^-4, 10^-3, 10^-2, 10^-1, 10^-0.5, 10^0}` (6 values). This is
  the extended grid used by V4 D3, so `mu = 10^-1` is not treated as an edge if
  a smaller value wins nearby.

For each `(lambda, mu)` and each validation slice:

1. Run the M2 lagged-diffusivity IRLS to at most 30 outer iterations with
   `store_iterates=True`, using the v2 solver tolerances
   (`CG_RTOL = 1e-6`, `IRLS_OUTER_TOL = 1e-4`).
2. Record PSNR at every iterate `K = 0, ..., k_i`, where `K = 0` is the initial
   `A^H y` image and `k_i` is the last iterate actually computed.
3. Pad the curve to `K = 0, ..., 30` by carrying the last computed PSNR forward
   for `K > k_i`. This is the **padded mean** rule: a slice that converged
   early keeps its converged value when the cap is raised. It is the only
   average used below.

For each `(lambda, mu)`:

4. Average the padded curves over all 30 validation slices.
5. Set `K*(lambda, mu)` to the smallest `K` whose mean is within `0.01 dB` of
   the maximum of that curve. This is the v3 tie-break, unchanged.

Across the grid:

6. Choose the `(lambda, mu)` whose `K*` has the highest padded validation mean.
7. If two cells are within `1e-9 dB`, break ties by: smallest `K*`, then
   smallest `mu`, then largest `lambda`. The last tie-break prefers more
   regularization only when the first two are exactly tied.
8. Freeze `(lambda*, mu*, K*)` for the cell and evaluate all 79 `recon_eval`
   slices once, with no further tuning.

## What must be reported

- The selected `(lambda*, mu*, K*)` for every `R`, the padded validation PSNR,
  and whether `lambda` or `mu` is on a grid boundary.
- The full padded validation curve at the selected cell, for every `R`.
- The v3 operating point and the v4.1 operating point side by side, with both
  validation and evaluation PSNR. Neither is hidden, even if the new rule
  selects the less favourable point.
- The patient-clustered inference for the v4.1 M2* against M0, M1, ADMM, PDHG
  and wavelet, exactly as in V4 D1. The v3 M2* inference remains as a
  sensitivity row.
- A sentence that the R = 4 ranking is operating-point dependent if the two
  operating points differ by more than the paired CI or lead to different
  rankings.

## What this design forbids

- Selecting on `recon_eval`, at any stage.
- Dropping the v3 operating point because the new one is worse, or reporting
  only the flattering point.
- Calling the result confirmatory or pre-registered. It is post hoc.
- Reusing the v3 `mu` grid unchanged while changing only `K`; that is precisely
  the defect this rule fixes.
- Adding a new `mu` or `lambda` value after seeing the validation grid. The grid
  above is closed.

## Outputs

- `results/followup/V4_1_joint_curves.csv` — per-slice padded curves.
- `results/followup/V4_1_joint_grid.csv` — per `(R, lambda, mu, K)` means.
- `results/followup/V4_1_selection.csv` — `K*` and value for every grid cell.
- `results/followup/V4_1_summary.json` — selected point per `R`, old-vs-new
  comparison, boundary flags.
- `results/followup/V4_1_m2star_eval.csv` — 79-slice evaluation at the selected
  point.
- `results/followup/V4_1_operating_points.csv` — old and new validation and
  evaluation PSNR side by side.
- `results/followup/V4_1_inference.csv` — patient-clustered inference for the
  v4.1 operating point.

The v3 files (`V3_m2star*.csv/json`, `V4_m2star_corrected.csv`) are not
overwritten. They remain the provenance of the v3.2/v4 artifact.
