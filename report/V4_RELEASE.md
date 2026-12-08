# v4 release record

This file records the current manuscript artifact. `paper-v3.2` and earlier tags
are retained for provenance and are **not** moved; `paper-v4` is the current
artifact. `paper-v2` remains immutable.

## Tags and commits

| Tag | Commit | Meaning |
| --- | --- | --- |
| `paper-v1` | `469a992` | first submitted version |
| `paper-v2` | `9323c1b` | immutable v2 manuscript |
| `paper-v3` | `f52b820` | v3 results, retained for provenance |
| `paper-v3.1` | `fb10b90` | corrected v3 manuscript |
| `paper-v3.2` | `2f0a6e5` | v3.1 plus wording and release-provenance fixes |
| `paper-v4` | this commit | corrected K*, clustered inference, matched high-R solvers, 15-fold quantum/HHL, IEEE Access edition |

Base of the bundle: `83488830b58d6d36a9bdd9bca3be3bd98411d99c`, the public
`origin/main` at the start of the v3 layer.

## What v4 changed

- **Corrected the R = 4 stop.** The v3 validation rule averaged PSNR at each
  `K` over the slices that ran that far; late `K` values were estimated on a
  shrinking subset, and `K = 15` was selected from the long-running tail.
  Recomputing with a padded mean gives `K = 1/2/3/5/11/16` at
  `R = 2/4/6/8/12/16`. The R = 4 evaluation changes from 30.28 to 30.35 dB.
  The old "PDHG +0.13 dB at R = 4" claim is withdrawn; it was an artefact of
  `K = 15`.
- **Patient-clustered inference (V4 D1).** Paired differences are patient means
  over 40 `recon_eval` patients, with a 10,000-draw patient bootstrap, Holm
  correction within each `(R, metric)` family, and a significance rule that
  requires both Holm `p < 0.05` and a CI excluding zero. At R = 4 ADMM leads
  M2* by 0.40 dB PSNR and 0.010 SSIM (Holm `p < 1e-7`); PDHG is statistically
  indistinguishable in PSNR and SSIM but has lower ROI-NMSE; M2* leads both
  solvers at R = 2/6/8.
- **Matched high-R solvers (V4 D2).** ADMM/PDHG were tuned and evaluated at
  R = 12/16 (matched λ = 0.01 on validation, 79 slices). Both are 0.05–0.19 dB
  below M2* in PSNR and, at R = 12, higher in ROI-NMSE, but 0.006–0.013 above
  it in SSIM. The high-R result is a metric trade-off, not a solver win.
- **Joint λ–μ grid (V4 D3).** A 42-cell joint grid at R = 2/4 selects the same
  `(λ, μ) = (0.01, 0.1)` as the sequential rule, with no edge optimum and zero
  gain.
- **K* stability (V4 D4).** Patient bootstrap and leave-one-patient-out select
  the corrected K at R ≤ 8; at R = 12/16 the bootstrap ranges are wider
  (10–12 and 15–19) with maximum regret 0.024 dB.
- **Quantum diagnostics (V4 D5).** All 15 patient-disjoint fold-runs: mean ZZ
  stable rank 1.02–1.19 and KTA 0.011–0.020 versus RBF 1.17–1.24 and
  0.022–0.030; geometric difference 404–788. RBF has consistently higher label
  alignment; both are small. E9 remains underpowered and no equivalence claim
  is made.
- **HHL cost (V4 D6).** A measured Jacobi-PCG baseline cuts 32×32 CG iterations
  by at most 2.96× at matched 1e-6; the charged HHL proxy remains ≥ 1.4e4× the
  matched CG proxy at the study precision. Across ε = 1e-3–1e-9 and
  κ × 0.1–10 the total/CG ratio spans 4.4 to 6.3e11.
- **IEEE Access edition (V4 D7).** Official `ieeeaccess.cls` with vendored
  Type-1 fonts, pdfLaTeX build, vector PDF line art, clean author block and
  biographies. Course footer, roll numbers, course date, and "report" wording
  removed. The E4 10/12 and F1 12/12 equivalence counts are named separately,
  and the M1 high-R collapse is stated with its dB values.

## Verification performed

| Check | Result |
| --- | --- |
| `python -m pytest -q` | 142 passed, 3 warnings |
| `make reproduce-tables` | `report/v3_generated.tex` unchanged |
| PDF build (pdfLaTeX, IEEE Access class) | 24 pages, exit 0, no undefined references |
| DOCX build (pandoc) | 12 inline figures, 18 tables, 2.36 MB |
| PDF text probes | no `??`; corrected 30.35 dB, ADMM 0.40 dB, PDHG ±0.05 dB, 15-fold quantum aggregate present |

Tectonic and pandoc are not vendored in the repository. `make reproduce` still
targets the analysis, not the typesetting.

## Bundle

- File: `CG-lens-paper.bundle`
- Created with `git bundle create CG-lens-paper.bundle 8348883..paper-v4`
- `git bundle list-heads` shows `refs/tags/paper-v4`
- Size and SHA-256: published alongside the bundle in the release record
  (`CG-lens-paper-v4.release.txt`); re-derive with `sha256sum`.

A bundle cannot contain the digest of itself, so the digest lives outside the
tagged tree in the release record, while `paper-v4` names the manuscript
commit.
