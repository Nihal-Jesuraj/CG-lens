# Follow-up scripts (D1--D7)

These scripts implement the post hoc sensitivity analyses reported in the paper. They
were **run after the primary results were known**; `results/followup/README.md` records
the claims and `results/followup/*_summary.json` mark their status as exploratory.

| Script | Purpose | Outputs |
| --- | --- | --- |
| `D1_converged_m2.py` | Re-solve M2 with a 150-outer / inner 1e-8 budget and report the cap gap. | `D1_converged_m2.csv`, `D1_psnr_curve.csv`, `D1_summary.json` |
| `D2_mu_grid_extension.py` | Add `mu=1e-1` on `recon_val` and test the upper edge. | `D2_tuning_mu_extended.csv`, `D2_summary.json` |
| `D3_m1_tight_rtol.py` | Re-solve M1 at `rtol=1e-10` and compare. | `D3_m1_tight_rtol.csv`, `D3_summary.json` |
| `D4_e4_inference.py` | Chance test, MDE and TOST equivalence for E4. | `D4_e4_chance.csv`, `D4_e4_equivalence.csv`, `D4_summary.json` |
| `D5_positive_control.py` | Deliberate image-degradation positive control. | `D5_positive_control.csv`, `D5_summary.json` |
| `D6_leakage_demo.py` | Patient-disjoint versus slice-level CV. | `D6_leakage_demo.csv`, `D6_summary.json` |
| `D7_optional_solvers.py` | Independent ADMM/PDHG TV, wavelet-l1, phase/Rician variants. | `D7_selftest.json`, `D7_solver_reference.csv`, `D7_phase_rician.csv`, `D7_summary.json` |
| `make_fig3_extended.py` | Fig. 3 with an R=8 row and one failure case. | `fig03_cases.csv`, `results/figures/fig03_examples.*` |

## Conventions

- Run from the repository root, for example `python scripts/followup/D1_converged_m2.py`.
- `--quick` uses a small slice subset for a smoke test; it is not a scientific result.
- Every script imports the same `config`, `src.common`, `src.metrics` and `src.recon`
  helpers as the main experiments, so data, masks and seeds are identical.
- The scripts deliberately do **not** overwrite `results/hyperparams.json` or any
  frozen table that the paper reads.
- D7 refuses to write image results unless all self-tests pass.
