# results_baseline — frozen pre-final snapshot

This directory is a **read-only snapshot** of `results/` taken before the final
paper run. It is kept so that earlier numbers can be compared with the committed
ones, for example to check that a table did not drift between runs.

- **No script, table or figure in the paper reads this directory.** The paper's
  generators use `results/` only.
- Do not edit files here. If a comparison is needed, copy the file out and diff it
  against the current `results/` file.
- It is safe to delete before archiving; it is not part of the reproduction path.
  The 14 MB is dominated by CSV/NPZ audit artefacts and PNG diagnostics.

The authoritative inputs for the paper are in `results/` and are hashed in
`results/manifest.json`. Regenerate that manifest with `python scripts/write_env.py`
after changing anything under `results/`.
