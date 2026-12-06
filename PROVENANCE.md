# Provenance

This file records the identifiers that can be fixed before the final tag is cut.
Values that depend on the final commit or on the bundle built from it cannot be
written into the tagged tree; they are recorded in the final release report and in
the annotation of the `paper-v2` tag.

## Repository

- Public repository: <https://github.com/Nihal-Jesuraj/CG-lens>
- Base commit for the incremental bundle: `83488830b58d6d36a9bdd9bca3be3bd98411d99c`
- Primary-results commit: `1045cbbc984d03f2952dd6830e922e0922a724b2`
- F1 design commit (committed before the F1 run):
  `72be8f5e042fecc0601228e50c12cbb1cb0e5b47`, 2026-12-05 13:39:11 +0530
- Final manuscript tag: `paper-v2` (the final commit is the commit this tag points to)
- Previous manuscript tag: `paper-v1` at
  `469a992d92c6d8e0d67e38e7a6ae7248a3923083` (not moved)
- Bundle: `CG-lens-paper.bundle` at the repository root
- Bundle SHA-256: recorded in the final release report (a bundle cannot contain
  the digest of itself, so this value is kept outside the tagged tree)

## Experiments

- Primary results used Python 3.13.9, NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3 and
  scikit-learn 1.7.2.
- The post hoc analyses (D1b--D7b, F1) were rerun with Python 3.13.9, NumPy 2.5.4,
  SciPy 1.18.1 and pandas 3.0.6, so re-execution is not guaranteed to be
  bit-identical.
- `results/manifest.json` hashes every committed result file; `results/env.json`
  records the environment and commit used to regenerate it.
- F1 is post hoc and not pre-registered. Its design is
  `scripts/followup/F1_DESIGN.md` at the F1 design commit above.
