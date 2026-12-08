# V4 claim matrix (post-run)

**Status:** post-run companion to `scripts/followup/V4_DESIGN.md` (committed
`fb8abab`, before any V4 run). It records what the V4 runs changed, the evidence
tier, and the wording the paper may use. It does **not** replace
`V3_CLAIM_MATRIX.md` for the v3 numbers that V4 did not touch; it supersedes the
V3 matrix only where a row below says so.

All V4 analyses are **post hoc relative to v2** and **exploratory** unless the
row says otherwise. No new patients, no new dataset, no new confirmatory family.
`paper-v2` remains immutable.

---

## 1. Deviations from the pre-run design

Two deviations are recorded here rather than hidden.

1. **D4 became a correction, not only a stability check.** The design said "no
   new operating point is adopted; the frozen K* stays". Recomputing the
   validation curve with a padded mean showed that the v3 rule averaged each
   `K` over the slices that happened to run that far. Because IRLS stops early
   on most slices, late `K` values were estimated on a shrinking subset and the
   R = 4 cell selected `K = 15` from the long-running tail. The corrected rule
   selects `K = 2`, worth +0.060 dB on validation. The paper adopts the
   corrected `K = 2`, reports the frozen `K = 15` as provenance, and says so in
   the text. Keeping the frozen point would leave a significant PDHG "win" that
   is an artefact of the biased mean.
2. **D2 is reported only if it finishes.** The matched high-R run is expensive
   (two solvers × seven λ values × 30 validation slices, then 79 evaluation
   slices, at R = 12 and 16). If it is not complete, the high-R paragraph says
   the matched comparison was not run at R > 8; no claim is made from it.

---

## 2. Master matrix

| ID | Question | Tier | Result | Allowed wording | Forbidden wording | Source |
| --- | --- | --- | --- | --- | --- | --- |
| **D1** | Are the v3 reconstruction differences distinguishable from zero with patient-clustered inference? | Post hoc (v4) | 40 patients / 79 slices; B = 10 000; Holm within five comparators per (R, metric). R = 4 PSNR: ADMM − M2* = +0.404 dB [0.330, 0.477], Holm p = 2.5e-10; PDHG − M2* = +0.049 dB [−0.039, 0.133], p = 0.22; wavelet − M2* = −0.971 dB, p < 1e-10. R = 4 ROI-NMSE: ADMM vs M2* +9.8e-5 [−1.9e-4, 4.1e-4], p = 0.91; PDHG vs M2* −4.7e-4, p = 0.012. At R = 2/6/8 M2* is significantly above both ADMM and PDHG on PSNR and ROI-NMSE. | "At R = 4 ADMM has a significantly higher PSNR and SSIM than M2*; PDHG is statistically indistinguishable from M2* in PSNR and SSIM, while its ROI-NMSE is lower. At R = 2/6/8 M2* leads both independent solvers." | "PDHG beats M2* at R = 4"; "ADMM beats M2* on the full set"; "M2* is best at every R"; any significance claim without the Holm/CI rule. | `results/followup/V4_recon_inference.csv`, `V4_recon_inference.json` |
| **D2** | Do matched-λ ADMM/PDHG still lose at R = 12/16? | Exploratory | Run complete: 79 slices, λ = 0.01 selected on 30 validation slices for both solvers. R = 12: M2* 25.61 dB vs ADMM 25.52 (+0.097 for M2*, CI [0.070, 0.126], Holm p = 2.3e-9) and PDHG 25.43 (+0.186, p < 1e-10); ROI-NMSE favours M2* by 4.6e-4 (p = 0.025) and 6.1e-4 (p = 0.022). R = 16: M2* leads by 0.046 dB (p = 1.2e-7) and 0.107 dB (p < 1e-10); ROI differences are not significant (p = 0.11). SSIM favours ADMM/PDHG at both cells (−0.013 and −0.006 for M2*, Holm p < 1e-8). ADMM costs 14.7 s/slice, PDHG 1.7 s, M2* 0.6 s. | "At R = 12 and 16 both matched solvers are 0.05–0.19 dB below M2* in PSNR and, at R = 12, higher in ROI-NMSE, but 0.006–0.013 above it in SSIM; the high-R result is a metric trade-off, not a solver win." | "Matched ADMM wins at high R"; "M2* dominates every metric at high R." | `V3_matched_highR_solvers.csv`, `V3_matched_highR_summary.json`, `V4_recon_inference.csv` |
| **D3** | Is μ = 0.1 an artefact of holding λ fixed? | Exploratory | 42-cell joint λ–μ grid at R = 2/4, 25 dB selected the same (λ, μ) = (0.01, 0.1) as the sequential rule; neither parameter on an edge; joint − sequential = 0.000 dB in both cells. | "The sequential λ–μ choice was jointly optimal in the two cells checked (R = 2/4)." | "The λ–μ grid is globally optimal"; "μ = 0.1 is the true optimum." | `V3_joint_tuning.csv`, `V3_joint_summary.json` |
| **D4** | Is K* stable to patient resampling, and is the v3 selection rule sound? | Exploratory | Corrected padded-mean K* = 1/2/3/5/11/16 at R = 2/4/6/8/12/16. Only R = 4 changes (15 → 2); corrected − frozen = +0.060 dB on validation and +0.069 dB on evaluation (30.28 → 30.35). Patient bootstrap and LOPO select the corrected K at R ≤ 8; at R = 12 the bootstrap 95% range is 10–12, at R = 16 it is 15–19, and the maximum regret is 0.024 dB. | "The corrected K* is stable at R ≤ 8. The v3 R = 4 K = 15 was an available-case-mean artefact; the corrected K = 2 changes the evaluation by 0.07 dB." | "K* is robust at all R" (R = 16 bootstrap range is 15–19); "the frozen K = 15 operating point is valid"; "K* was estimated on all 30 slices at every K." | `V3_m2star_val_curves.csv`, `V4_kstar_robustness.json`, `V4_m2star_corrected.csv` |
| **D5** | Do the quantum diagnostics depend on the fold? | Post hoc (v4) | All 15 fold-runs × 4 levels. Mean over runs: ZZ stable rank 1.02–1.19, RBF 1.17–1.24; ZZ KTA 0.011–0.020, RBF 0.022–0.030; geometric difference 404–788 (s.d. up to 1137). RBF alignment is higher at every level; both alignments are small. | "Across all 15 fold-runs the RBF kernel has consistently higher label alignment than the ZZ kernel, although both are small; the kernels induce different geometries." | "The quantum kernel has lower label alignment" (true on the representative fold but not the right summary here — say RBF is higher); "the quantum kernel is equivalent to RBF." | `V3_quantum_diagnostics.csv`, `V3_quantum_diagnostics.json` |
| **D6** | Does the HHL gap survive a stronger classical baseline and a precision sweep? | Post hoc (v4) | Jacobi-PCG cuts 32×32 CG iterations by at most 2.96× at matched 1e-6 tolerance (399 → 135 at μ = 1e-4). Charged HHL remains ≥ 1.4e4× the matched CG proxy and ≥ 1.5e4× the PCG proxy at ε = 1e-6. Across ε = 1e-3–1e-9 and κ × 0.1–10 the total/CG ratio spans 4.4 to 6.3e11. | "At the study precision the charged HHL proxy is 1.3e3–2.0e7× the CG work proxy; a loose precision and a better-conditioned operator can bring the proxies within one order of magnitude." | "HHL is faster/slower in runtime"; "the gap is universal"; "the gap closes under plausible constants." | `V3_hhl_cost.csv`, `V3_hhl_pcg.csv`, `V3_hhl_sensitivity.csv`, `V3_hhl_summary.json` |
| **D7** | Is the manuscript an IEEE Access submission? | Editorial | `ieeeaccess.cls` builds with pdfLaTeX and the vendored fonts; course footer, roll numbers, course date and report wording removed; corresponding author, verified e-mail, biographies and COI added; listings moved before the references; vector PDF figures used where available; the 10/12 (E4) vs 12/12 (F1) wording and the M1 high-R collapse are explicit. | "IEEE Access manuscript." | "Course project report"; "22MAT220"; any invented author metadata. | `report/CG_Lens_Project_Report.tex`, `report/ieeeaccess/`, `report/CG_Lens_Project_Report.pdf` |

---

## 3. Allowed-claim sentences

1. "At R = 4 and 25 dB, the corrected M2* (K = 2) reaches 30.35 dB; matched ADMM
   is 0.40 dB higher (Holm p < 1e-9), PDHG is statistically indistinguishable
   (+0.05 dB, p = 0.22), and M2* leads both at R = 2/6/8." **[D1, D4]**
2. "The v3 R = 4 stop was K = 15; the corrected padded-mean rule gives K = 2.
   The correction changes evaluation PSNR by 0.07 dB and removes the apparent
   PDHG advantage." **[D4]**
3. "The sequential λ–μ choice was jointly optimal at R = 2 and R = 4 on the
   42-cell grid." **[D3]**
4. "Across all 15 fold-runs, the RBF kernel has higher label alignment than the
   ZZ kernel, but both alignments are small; E9 remains underpowered." **[D5]**
5. "At ε = 1e-6 the charged HHL proxy remains 1.3e3–2.0e7× the CG work proxy;
   across ε = 1e-3–1e-9 and κ × 0.1–10 the ratio spans 4.4–6.3e11." **[D6]**
6. "The E4 TOST declares 10 of 12 pairs equivalent; the F1 TOST declares all 12
   pairs equivalent. These are different families." **[D7, v3 C7/F1]**

## 4. Must-not-state list

1. "PDHG beats M2* at R = 4." **[D1]** — false after the corrected K.
2. "ADMM beats M2* overall." **[D1]** — only at R = 4 on PSNR/SSIM.
3. "The frozen K = 15 at R = 4 is a valid validation-selected stop." **[D4]** —
   it is an available-case-mean artefact.
4. "K* is robust at all R." **[D4]** — the R = 16 bootstrap range is 15–19.
5. "The quantum kernel has lower alignment than RBF." **[D5]** — RBF is higher;
   say that, not the reverse.
6. "The HHL gap is universal." **[D6]** — it depends on ε and κ.
7. "10/12 and 12/12 are the same family." **[D7]** — E4 and F1 respectively.
8. "Clinical utility / external validity / 10/10." **v3 N4** — not available
   from this cohort.
