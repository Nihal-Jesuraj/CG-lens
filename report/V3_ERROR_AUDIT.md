# V3 error audit

Status: editorial audit for the v3 revision. The v2 tag is not changed.

| Item | Verdict | Evidence | Action |
| --- | --- | --- | --- |
| Cover date says November 2026 but the v2 commits are dated December 2026 | Real | `report/CG_Lens_Project_Report.tex` line 63; `git log` shows v2 on 2026-12-06 | Change the cover date to December 2026. |
| Noise-free SSIM sentence quotes 25 dB values | Real | Line 420 says "SSIM shows the largest gap (0.900 versus 0.778 at R=4)" immediately after the noise-free PSNR; the noise-free table gives M2 0.9508 and M0 0.8402 | Split the sentence: 25 dB uses 0.900/0.778; noise-free uses 0.951/0.840. |
| `benchmark.json` numbers are unintroduced | Partly real | Line 420 gives 0.56/0.03/0.02 s but only the M2 averaging and slice count are stated; `results/benchmark.json` has `per_method_seconds` means 0.5619/0.0290/0.0194 | Add a short caption/definition: 10 slices, R=4, 25 dB, M2 mean over three (lambda, mu) settings, `benchmark.json` column `per_method_seconds.*.mean`. |
| 52 vs 58 CG iterations | Not an error in the text | `results/e2a2_cg.csv` has 59 rows; the first `resid_rel < 1e-9` is `k = 52`. The text's "about 1e-9 after 52 iterations" matches the data | Keep 52. If a figure label says 58, regenerate or annotate it as the run length, not the 1e-9 crossing. |
| SMO threshold 10^-2 vs 10^-3 | Cosmetic | `config.SMO_TOL = 1e-3`; text and Table XIV use 1e-3; the QP interior-point gap is larger (about 10^-2) but that is a different solver | Keep 1e-3. No scientific change. |

## Reproduction

- `results/e2a2_cg.csv`: `k`, `resid_rel`; first `k` with `resid_rel < 1e-9` is 52.
- `results/benchmark.json`: `per_method_seconds.M0/M1/M2.mean` = 0.0194 / 0.0290 / 0.5619 s.
- `results/e1_summary.csv`: noise-free R=4 SSIM M0 0.8402, M2 0.9508.
- `config.py`: `SMO_TOL = 1e-3`.

No other change from the five-item list is justified by the committed files.
