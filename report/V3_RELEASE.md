# v3.2 release record

This file records the current manuscript artifact. `paper-v3` and `paper-v3.1`
are retained for provenance and are **not** moved; `paper-v3.2` is the current
artifact.

## Tags and commits

| Tag | Commit | Meaning |
| --- | --- | --- |
| `paper-v1` | `469a992` | first submitted version |
| `paper-v2` | `9323c1b` | immutable v2 manuscript |
| `paper-v3` | `f52b820` | v3 results, but still contains the R=12/16 contradiction and the "removed the clipping" wording |
| `paper-v3.1` | `fb10b90` | corrected v3 manuscript (μ extension, R=12/16, aggregation, Protocol A), rebuilt PDF/DOCX |
| `paper-v3.2` | this commit | v3.1 plus the early-stopping wording, wavelet SSIM caveat, and release-provenance fixes |

Base of the bundle: `83488830b58d6d36a9bdd9bca3be3bd98411d99c`, the public
`origin/main` at the start of the v3 layer.

## What v3.2 changed

- Corrected "early stopping matters most at high acceleration." At R=12/16 the
  selected stop is K*=11/16, which is **later** than K=3; the gain over the
  30-iteration endpoint is ≈0. The accurate statement is that the fixed K=3
  rule under-stops at high acceleration and K* is 0.67/0.76 dB above it. No
  numbers changed.
- Added the wavelet-ℓ1 R=4 SSIM result to the main solver paragraph
  (0.863 versus 0.844 for M2*, despite 0.90 dB lower PSNR).
- Scoped the high-R wavelet gap correctly: 2.4/2.3 dB below M2* at R=12/16,
  not the 0.9 dB minimum from R=4.
- Synced the allowed-claim list in `V3_CLAIM_MATRIX.md` with the corrected C3
  and C1b rows (the old "still at the grid edge" sentence is gone).
- Fixed the matched-tuning `split` label in `V3_recon.py`; future reruns label
  tuning rows `recon_val`. The committed v3.1 CSV keeps the old label and is
  disclosed in the claim matrix.
- Corrected the README version table and the bundle fetch command. The bundle
  stores a tag ref, not `main`, so the old `git fetch ... main` command fails.
- Published `paper-v1`, `paper-v2`, and `paper-v3` on `origin`.
- Added a table-regeneration check (`make reproduce-tables`) to CI.
- Rebuilt the PDF (22 pages) and DOCX (17 tables, 12 inline figures).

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
| `python -m pytest -q` | 142 passed, 3 warnings |
| `make reproduce-tables` | `report/v3_generated.tex` unchanged |
| PDF build (Tectonic 0.17.0) | 22 pages, exit 0, no undefined references |
| PDF text probes | contains "under-stops", "also has higher SSIM", "2.4 and 2.3"; no "early stopping matters most" |
| DOCX build (pandoc 3.8) | 12 inline figures, 17 tables, 2.36 MB |

Tectonic and pandoc are not vendored in the repository. `make reproduce` still
targets the analysis, not the typesetting.

## Bundle

- File: `CG-lens-paper.bundle`
- Created with `git bundle create CG-lens-paper.bundle 8348883..paper-v3.2`
- `git bundle verify` reports it is okay and requires
  `83488830b58d6d36a9bdd9bca3be3bd98411d99c`
- `git bundle list-heads` shows `refs/tags/paper-v3.2`
- Size and SHA-256: published alongside the bundle in the release record
  (`CG-lens-paper-v3.2.release.txt`); re-derive with `sha256sum`.

A bundle cannot contain the digest of itself, so the digest lives outside the
tagged tree in the release record, while `paper-v3.2` names the manuscript
commit. Re-derive it with
`sha256sum CG-lens-paper.bundle` (macOS/Linux) or
`Get-FileHash CG-lens-paper.bundle -Algorithm SHA256` (Windows).

## Standing limits (unchanged)

- No universal-winner claim: tuned TV leads PSNR at R=2/6/8, ADMM at R=4,
  wavelet-l1 at R=4 on SSIM, and PDHG never leads.
- R=12/16 classification is a null result and underpowered (MDE 0.075-0.119);
  the CIs cover zero.
- The segmentation pilot failed its pre-fixed gate (Dice 0.315) and is a
  no-go, not a negative result.
- Quantum runs remain exploratory and underpowered; there is no TOST or
  equivalence claim. The HHL comparison is a gate-count proxy only.
- The v3 layer is public at `origin/main`; the tags `paper-v1` through
  `paper-v3.2` are published.
