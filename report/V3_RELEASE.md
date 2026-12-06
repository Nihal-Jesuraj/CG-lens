# v3.1 release record

This file records the artifacts of the corrected v3 revision. `paper-v3` is
kept for provenance and is **not** moved; `paper-v3.1` is the corrected
artifact.

## Tags and commits

| Tag | Commit | Meaning |
| --- | --- | --- |
| `paper-v1` | `469a992` | first submitted version |
| `paper-v2` | `9323c1b` | immutable v2 manuscript |
| `paper-v3` | `f52b820` | v3 results, but still contains the R=12/16 contradiction and the "removed the clipping" wording |
| `paper-v3.1` | `fb10b90` | corrected v3 manuscript, rebuilt PDF/DOCX |

Base of the bundle: `83488830b58d6d36a9bdd9bca3be3bd98411d99c`, the public
`origin/main` at the start of the v3 layer (18 commits are carried).

## What v3.1 changed

- Ran the C3 `mu`-grid edge extension (`scripts/followup/V3_mu_extension.py`,
  outputs `results/followup/V3_mu_extension.csv` and
  `V3_mu_extension_summary.json`). At fixed `lambda = 1e-2` and 25 dB,
  `mu = 10^-1` gives 33.69/30.25 dB at R=2/4, while `10^-0.5` gives
  33.47/29.67 dB and `10^0` gives 33.16/29.34 dB. The optimum is therefore
  interior to the extended grid, and the paper says that instead of
  "removed the frozen-grid clipping".
- Replaced the R=12/16 sentence ("does not transfer ... fixed K=3 is better")
  with the measured result: `K*` is 0.67/0.76 dB above fixed `K=3`.
- Removed the patient-level/slice-level aggregation mix in the R=2/R=4
  sentence; the text now reports validation gains and the 30-iteration
  evaluation endpoints separately.
- Added `report/V3_CLAIM_MATRIX.md`, the post-run claim ledger.
- Added the `V3_mu_extension` stage to `make reproduce-v3` and recorded the
  extension in `report/REVISION_LEDGER.md`.
- Stated that the high-R classifier is Protocol A, matching what was run.
- Made `report/make_docx.py` portable: platform temp path, UTF-8 body, and
  pandoc run from `report/` so the PNG figures embed.

## Verification performed

| Check | Result |
| --- | --- |
| `python -m pytest -q` | 142 passed, 3 warnings (112 s) |
| `python scripts/followup/V3_collect.py` | `V3_collected.json` includes `mu_extension` |
| `python scripts/followup/V3_tables.py` | `report/v3_generated.tex` regenerated; content identical (line endings only) |
| PDF build (Tectonic 0.17.0) | 22 pages, exit 0, no LaTeX/reference errors (underfull-box warnings only) |
| PDF text probes | contains "interior optimum", "classifier (Protocol A)", "0.67", "0.76"; does not contain "does not transfer to R" |
| DOCX build | 12 inline figures, 17 tables, 2.37 MB |

Tectonic and pandoc are not vendored in the repository; both were used from
portable downloads because neither TeX nor pandoc was installed on the build
machine. `make reproduce` still targets the analysis, not the typesetting.

## Bundle

- File: `CG-lens-paper.bundle` (15,343,913 bytes)
- Created with `git bundle create CG-lens-paper.bundle 8348883..paper-v3.1`
- `git bundle verify` reports it is okay and requires
  `83488830b58d6d36a9bdd9bca3be3bd98411d99c`
- SHA-256: `F67EE1A5211ACD7E8E4E811B64BA705F18207DFEB1C42EA1808E79E1D9F78A28`

A bundle cannot contain the digest of itself, so this file is committed after
the bundle is built and is not part of the bundle; it lives at `HEAD`, while
`paper-v3.1` names the manuscript commit. Re-derive the digest with
`Get-FileHash CG-lens-paper.bundle -Algorithm SHA256` or
`sha256sum CG-lens-paper.bundle`.

## Standing limits (unchanged by v3.1)

- No universal-winner claim: tuned TV leads PSNR at R=2/6/8, ADMM at R=4,
  wavelet-l1 at R=4 on SSIM, and PDHG never leads.
- R=12/16 classification is a null result and underpowered (MDE 0.075-0.119);
  the CIs cover zero.
- The segmentation pilot failed its pre-fixed gate (Dice 0.315) and is a
  no-go, not a negative result.
- Quantum runs remain exploratory and underpowered; there is no TOST or
  equivalence claim. The HHL comparison is a gate-count proxy only.
- The v3 layer is not pushed to the public `origin`; only the base commit is
  public.
