PY ?= python3

.PHONY: test reproduce reproduce-v3 reproduce-tables

test:
	$(PY) -m pytest -q

# Full primary pipeline (frozen data and hyperparameters).  See README.md.
# The v3 stages are not rerun here because they are post hoc; this target
# reruns the primary pipeline and rebuilds the v2 and v3 tables.
reproduce:
	$(PY) run_all.py --n-jobs 4
	$(PY) scripts/followup/V3_collect.py
	$(PY) scripts/followup/V3_tables.py
	$(PY) scripts/write_env.py

# Table-only check: no dataset, no experiment rerun, no tracked-file writes
# beyond the generated table.  Fails if the committed table drifts from the
# committed V3_collected.json.  CI uses this.
reproduce-tables:
	$(PY) scripts/followup/V3_tables.py
	git diff --exit-code -- report/v3_generated.tex

# v3 follow-ups.  Requires the primary results to exist.  The design and claim
# matrix are in scripts/followup/V3_DESIGN.md; the stage order matters because
# M2* and the wavelet baseline supply the operating points used downstream.
reproduce-v3:
	$(PY) scripts/followup/V3_recon.py --stage m2tune --n-jobs 4
	$(PY) scripts/followup/V3_mu_extension.py --n-jobs 4
	$(PY) scripts/followup/V3_recon.py --stage wavelet --n-jobs 4
	$(PY) scripts/followup/V3_recon.py --stage m2star --n-jobs 4
	$(PY) scripts/followup/V3_recon.py --stage matched --n-jobs 4
	$(PY) scripts/followup/V3_recon.py --stage highR --n-jobs 4
	$(PY) scripts/followup/V3_classification.py --n-jobs 4
	$(PY) scripts/followup/V3_segmentation.py --stage all
	$(PY) scripts/followup/V3_quantum_diagnostics.py
	$(PY) scripts/followup/V3_hhl_cost.py
	$(PY) scripts/followup/V3_collect.py
	$(PY) scripts/followup/V3_tables.py
	$(PY) scripts/write_env.py
