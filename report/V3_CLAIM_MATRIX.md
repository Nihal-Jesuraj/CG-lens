# V3 claim matrix (post-run)

**Status:** post-run companion to `scripts/followup/V3_DESIGN.md`. The pre-run design fixed C1–C9 before the v3 runs; this file records what the runs actually showed, the evidence tier, the exact wording the paper may use, and the residual risk. The v2 manuscript is **not pre-registered**. `paper-v2` is immutable; `paper-v3.2` is the current revision (`paper-v3` and `paper-v3.1` are retained for provenance). Draft date: **2026-12-06**; v3.2 wording fixes added 2026-12-07.


> **V4 correction notice (2026-12-08).** Three v3 rows are superseded by
> `report/V4_CLAIM_MATRIX.md`; the historical text below is kept for provenance.
> (i) C1/C4: the v3 R = 4 `K = 15` was an available-case-mean artefact; the
> corrected padded-mean stop is `K = 2`, and the R = 4 M2* evaluation is 30.35 dB,
> not 30.28 dB. (ii) C4/N1: with patient-clustered inference, ADMM leads at
> R = 4 by 0.40 dB (Holm p < 1e-9) on PSNR and SSIM, but PDHG is statistically
> indistinguishable from M2* (+0.05 dB, p = 0.22) and does not lead; the old
> "+0.48/+0.13, PDHG never leads" wording is replaced. (iii) The 10/12 and 12/12
> equivalence counts refer to E4 and F1 respectively and must be named.

> **V4.1 joint-rule notice (2026-12-08).** A second correction supersedes the
> v4 row above. The v4 rule padded K but held mu fixed; the v4.1 rule re-selects
> lambda, mu and K jointly on a padded mean over all 30 `recon_val` slices, with
> the rule committed in `V4_1_DESIGN.md` (`4a61ec3`) before the grid run. At
> R = 4 it selects (lambda, mu, K) = (0.01, 0.01, 2) and evaluates at 30.90 dB;
> the padded validation mean is 30.88 dB at mu = 0.01 against 30.32 dB at
> mu = 0.1, so the earlier mu = 0.1 reading was itself an available-case-mean
> artefact. The paired M2* - ADMM difference is then **+0.15 dB [0.09, 0.22]**
> (Holm p = 6.3e-5), not the v4 -0.40 dB. All three R = 4 points are reported in
> `tab:v4points`. Because both rules are post hoc and ADMM's stopping was not
> tuned, the R = 4 solver ranking is **unresolved**; the v3 and v4 rows below are
> kept as provenance, not as the current operating point. The other five cells
> are unchanged in K (R = 12/16 keep K = 11/16).

**Provenance of the "pre-declared" label.** This checkout *is* a git repository. `git log` shows `264ed42 "v3 design: claim-to-experiment matrix committed before v3 runs"` as the parent of `f52b820 "v3: matched TV baselines, high-R stress test, segmentation pilot, and quantum diagnostics"`; the tags are `paper-v1`, `paper-v2` (`9323c1b`) and `paper-v3` (`f52b820`). The v3 design therefore precedes the v3 run: C1–C4 are **pre-declared relative to v3**, and **post hoc relative to v2**. Do not call v2 or v3 "pre-registered".

**How to use this file.** This is the single source of truth for what the v3 revision may claim. A sentence may ship only if it is in §3 or is a direct paraphrase of one matrix row. If a new sentence needs a number not in a row, add the row first. If a run does not appear here, it cannot enter the paper. The matrix is deliberately **closed**: the v3 work is finished; new analyses need new data, not another thread.

---

## 1. Evidence-tier legend

| Tier | What it means | What it permits | What it forbids |
| --- | --- | --- | --- |
| **Pre-declared (v3)** | Fixed in `V3_DESIGN.md` before the v3 run; C1–C4 in the design matrix. | A claim about the v3 operating point, with the stated decision rule and outputs. | Calling it a v2 pre-registration, a clinical pre-registration, or confirmatory evidence independent of v2. |
| **Post hoc (v3)** | Designed after the v2 results were known, run under the v3 rules; C7–C8 and the synthesis. | Descriptive/sensitivity claims, explicitly labelled post hoc; diagnostic explanations of a null. | Confirmatory claims, equivalence claims, or promoting a diagnostic to a powered test. |
| **Exploratory** | Descriptive only; C5, C6, R=12/16, E9 exploratory runs. | Trend, breakpoint, CI, MDE, and go/no-go reporting. | A break, a benefit, a Dice-based conclusion, or any equivalence claim. |
| **Editorial** | Presentation/provenance only; C9, P1, ceiling. | Correcting verified errors, stating provenance honestly. | A scientific claim or a change to a frozen number. |

**Tier rule for this revision.** "Pre-declared (v3)" is a statement about *when the rule was fixed*, not about *how strong the evidence is*. Every v3 number is still post hoc relative to the v2 primary family. The paper's three-tier paragraph (`CG_Lens_Project_Report.tex` line 342) is correct; the design matrix's "Pre-declared (v3)" label must be read through that paragraph. Put a tier label on every v3 table, subsection and claim sentence; an unlabelled v3 number defaults to exploratory.

---

## 2. Master matrix

**14 rows: C1–C9 plus five post-run rows (C1b, C5b, N1, P1, N4).** C3's partial status is flagged inside its own row. All numbers are slice-level means over 79 `recon_eval` slices unless the row says validation (30 slices, `recon_val`) or fold-level. `Δ` means the v3 method minus the stated comparator.

| ID | Claim as testable statement | Experiment / script | Tier | Status | Result (number + source path:column) | Gate / decision outcome | Allowed wording | Forbidden wording | Where reported | Residual risk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **C1** | A validation-selected early-stopped TV method (M2*) is a defensible tuned-TV operating point: select K per (R,SNR) on `recon_val`, freeze, evaluate all 79 `recon_eval` slices. | `V3_recon.py --stage m2tune,m2star`; `V3_m2_tuning.csv`, `V3_m2star_selection.csv`, `V3_m2star.csv` | Pre-declared (v3) | complete | K*=1/15/3/5/11/16 at R=2/4/6/8/12/16 (25 dB). Eval PSNR 34.01/30.28/29.11/27.75/25.61/24.14 dB. Δ vs K=30: +0.183/+0.00005/+0.526/+0.258/+0.042/+0.002 dB. Δ vs fixed K=3: +0.108/−0.056/0.000/+0.116/+0.667/+0.756 dB. Matvecs 18.5/155.9/94.3/177.3/1251.9/1862.7 vs 105.5/156.4/600.1/680.6/2844.4/3125.7 (ratios 0.18/1.00/0.16/0.26/0.44/0.60). Sources: `V3_m2star_selection.csv:selected,K`; `V3_m2star_summary.json:summary[*]` (`psnr_mean`,`matvecs_mean`,`outer_cap`); `V3_collected.json:m2star[*]` (`delta_vs_30`,`delta_vs_k3`,`delta_vs_k5`), `high_r` (`psnr`) for R=12/16. | K<30 in all six cells, so report gain and matvec ratio. Gain vs K=30 is real at R=2 (+0.18), R=6 (+0.53) and R=8 (+0.26); ~0 at R=4/R=12/R=16; vs fixed K=3 it is **negative** at R=4 (−0.056). | "M2* is a validation-selected tuned-TV operating point. Its PSNR gain over the 30-iteration endpoint is +0.18/+0.00/+0.53/+0.26/+0.04/+0.00 dB at R=2/4/6/8/12/16." | "M2* always beats fixed 3/5"; "the 30-iteration endpoint is the best"; "K* selection is robust." | §V3 recon (tex 453–456); Table `tab:v3compare`; `v3_generated.tex`; ledger v3 rows | K* is selected on a noisy 30-slice validation curve. The R=4 K=15 spike (30.397 dB) is followed by a 1.1 dB drop at K=16 and may be a slice-dropout artifact; its eval Δ vs K=30 is +0.00005 dB. The implemented rule is a 0.01 dB tolerance band, not the "top two" tie-break written in `V3_DESIGN.md` (see §7, item 1). |
| **C1b** | The fixed K=3 rule under-stops at high acceleration: K* is above K=3 at R=12/16. | Same as C1. | Pre-declared (v3), derived from C1 | complete | Δ vs fixed K=3: +0.667 dB at R=12 (K*=11), +0.756 dB at R=16 (K*=16), 25 dB. Sources: `V3_collected.json:m2star[9].delta_vs_k3`, `m2star[11].delta_vs_k3`; `V3_m2star_selection.csv`. | Supports "the fixed K=3 rule under-stops at high R"; **contradicts** the old `.tex` sentence "does not transfer to R=12–16, where fixed K=3 is better" (removed). | "At R=12/16 the validation-selected K* is 0.67/0.76 dB above fixed K=3, and K*=11/16 is later than K=3." | "Early stopping matters most at high R" (the optimum there is K=11/16, not early); "early stopping does not transfer to R=12/16"; "fixed K=3 is better at high R." | §V3 recon; ledger `M2* validation-selected stop` | Fixed in v3.1/v3.2: the text now says the fixed K=3 rule under-stops; K* is later, not earlier. |
| **C2** | Wavelet-ℓ1/FISTA is the fourth baseline in the tuned comparison (M0, M1, M2, wavelet-ℓ1) and is a fair standard check on whether TV is special. | `V3_recon.py --stage wavelet`; `V3_wavelet.csv`, `V3_wavelet_summary.json`; smoke/objective tests in `tests/test_v3_recon.py` | Pre-declared (v3) | complete | 25 dB PSNR 32.21/29.38/27.72/26.13/23.17/21.82; SSIM 0.904/0.863/0.793/0.699/0.490/0.385; ROI-NMSE 0.00491/0.00992/0.01379/0.02013/0.04210/0.05176; matvecs 800/720/608/607/781/800. Sources: `V3_wavelet_summary.json:summary[*]` (`psnr_mean`,`ssim_mean`,`roi_nmse_mean`,`matvecs_mean`). At R=4 wavelet SSIM 0.863 > M2* 0.844, while PSNR 29.38 < 30.28 and ROI 0.00992 > 0.00670. | Wavelet does not beat M2* on PSNR at any R, so the central claim does not change. It beats SSIM at R=4 only. Fair baseline, not a replacement. | "Wavelet-ℓ1 is a fair standard baseline. It is 0.9–1.8 dB below M2* in PSNR at 25 dB and costs 607–800 matvecs at R≤8, but it has higher SSIM than M2* at R=4." | "Wavelet is competitive with M2* overall"; "wavelet beats TV." | §V3 recon (tex 460); Table `tab:v3compare`; ledger | At R=12/16 M2* uses 1252/1863 matvecs vs wavelet 781/800, so M2* is not always cheaper. The R=16 25 dB wavelet λ is 3.16e-5, below the declared 1e-4 grid, reached by edge extension. |
| **C3** | Adding μ=1e-1 removes the frozen-grid clipping at R=2 and R=4, 25 dB. | `V3_recon.py --stage m2tune`; `D2_summary.json`; `V3_m2_tuning.csv` | Pre-declared (v3) | complete | μ=0.1 selected at R=2 and R=4, 25 dB; validation PSNR +0.389/+0.266 dB vs μ=0.01. The design's extension step was run: at fixed λ, μ=10^-0.5 and 10^0 give 33.47/33.16 dB at R=2 and 29.67/29.34 dB at R=4, both below μ=0.1. Sources: `V3_m2_tuning.csv:mu,delta_psnr`; `V3_mu_extension.csv:mu,psnr_val`; `V3_mu_extension_summary.json:summary[*].best_mu`. | The optimum stays at 10^-1 on the extended grid, so the accurate claim is "interior optimum of the extended grid", not "removed the clipping" without qualification. | "Adding μ=1e-1 moves the selected μ to 1e-1 and raises validation PSNR by 0.389/0.266 dB at R=2/4 (25 dB); extending the grid once more to 1e-0.5 and 1e0 lowers validation PSNR, so 1e-1 is an interior optimum of the extended grid." | "μ=1e-1 is the global optimum" (only λ=0.01 was held fixed); "the grid is unbounded"; "0.1 is the true optimum." | §V3 recon (tex 456); limitations bullet (tex 837); ledger `M2 μ grid extension` | The extension holds λ fixed at the selected value; a joint λ-μ extension was not run. The `.tex` aggregation mix (patient-level old vs slice-level new) is fixed: the text now reports validation gains and the 30-iteration endpoints separately. |
| **C4** | Matched-λ ADMM/PDHG on all 79 slices confirm or refute the six-slice D7b ranking. | `V3_recon.py --stage matched`; `V3_matched_tuning.csv`, `V3_matched_solvers.csv`, `V3_matched_summary.json` | Pre-declared (v3) | complete | PSNR at R=2/4/6/8: M2* 34.01/30.28/29.11/27.75; ADMM 33.76/30.76/28.98/27.71; PDHG 33.58/30.41/28.54/27.24. ADMM leads only R=4 (+0.48 dB); PDHG never leads. ADMM is 0.04–0.25 dB below M2* at R=2/6/8; PDHG 0.43–0.57 below. Wall: ADMM 6.4–10.7 s; PDHG 2.1–2.4 s; M2* 0.013–0.078 s. Sources: `V3_collected.json:comparison_25db` (`m2star_psnr`,`admm_psnr`,`pdhg_psnr`,`admm_wall`,`pdhg_wall`); `V3_matched_summary.json:summary[*]`. | The six-slice D7b ranking does **not** generalize. Report the full set; the ranking is operating-point dependent; no method is universally best. | "On all 79 slices M2* has the highest mean PSNR at R=2/6/8; matched-λ ADMM has the highest at R=4 (+0.48 dB); PDHG does not lead at any R. No method is universally best." | "ADMM/PDHG confirm the six-slice ranking"; "ADMM beats M2* on the full set"; "M2/IRLS is the best TV solver." | §V3 recon (tex 459–462); Table `tab:v3compare`; Abstract; Conclusion | No paired significance test for solver differences; wall time uses different budgets (ADMM 400, PDHG 2500) and is not like-for-like. Matched solvers were not run at R=12/16, so C4 covers R≤8. `V3_matched_tuning.csv:split` says `recon_eval` for 30 unique `recon_val` slices (metadata bug; see §7, item 6). |
| **C5** | The classification null may break at higher acceleration: extend R to 12/16 at 25 dB. | `V3_recon.py --stage highR`; `V3_classification.py`; `V3_highR_recon.csv`, `V3_highR_classification.csv` | Exploratory | complete | Original BA 0.629. R=12: M0 0.662, M1 0.662, M2* 0.649, wavelet 0.654. R=16: 0.663/0.663/0.650/0.651. All Δ vs original positive; every 95% CI covers 0; MDE 0.075–0.119. Sources: `V3_highR_classification_summary.csv:ba_mean,delta_vs_original,delta_ci_lo,delta_ci_hi,mde_alpha05_power80`. | No break can be claimed. The null persists to R=16 but the test is underpowered; M0 ≥ M2* means there is no fidelity dose-response. Report only the descriptive trend/breakpoint; do not turn either into a benefit. | "At R=12/16 balanced-accuracy differences versus original are within sampling error (all CIs cover zero; MDE 0.075–0.119); the null persists up to R=16 and the comparison is underpowered." | "High acceleration breaks the null"; "reconstruction improves classification at R=12/16"; "M2* preserves diagnosis better than M0"; "the null is proven." | §V3 high-R (tex 464); Table `tab:v3highR`; Abstract; Limitations (tex 843) | Protocol A only (no Protocol B); 15 fold-runs; positive point estimates are consistent with the known intensity bias, not spatial fidelity; M0 and M1 are numerically identical at R≥12. |
| **C5b** | At R=12/16, M1 collapses to M0, so the high-R comparison is effectively M0 vs M2*/wavelet. | `V3_recon.py --stage highR` | Exploratory | complete | R=12: M1 22.393817 vs M0 22.393744 dB (Δ 7.3e-5), matvecs 2.10. R=16: 21.479539 vs 21.479531 (Δ 8.1e-6), matvecs 2.00. Sources: `V3_collected.json:high_r` (`psnr`,`matvecs`); `V3_highR_recon.csv:psnr,matvecs`. | M1 is not a meaningful high-R baseline; report it as ≈M0, not as a separate method. | "At R=12/16 M1 is numerically indistinguishable from zero filling (PSNR difference <1e-4 dB)." | "M1 is a competitive high-R baseline"; "M1 preserves some structure at R=12/16." | §V3 high-R; Table `tab:v3highR` | Expected from M1's tiny λ (D3); it is a λ-choice limitation, not a CG failure. |
| **C6** | A fine-detail segmentation task may expose fidelity loss that coarse classification misses. | `V3_segmentation.py`; `V3_segmentation_pilot.csv`, `V3_segmentation_pilot.json` | Exploratory | **no-go** | Mean Dice 0.315, SD 0.250, fold range 0.190–0.423 (range 0.233), mean HD95 38.2 px. Gate dice 0.6, range 0.15, floor 0.45; `passed=false`. Sources: `V3_segmentation_pilot.json:gate` (`mean_dice`,`dice_sd`,`fold_range`,`mean_hd95`,`passed`). | No-go: do not interpret reconstructed-image Dice; fall back to ROI-NMSE and state the limitation. | "The segmentation pilot failed its pre-fixed stability gate (mean Dice 0.315, fold range 0.233); reconstructed-image Dice is not interpreted and ROI-NMSE remains the only fine-detail proxy." | "Segmentation confirms/refutes fine-detail loss"; "the U-Net preserves tumor boundaries"; "Dice on reconstructions is X." | §V3 segmentation (tex 466); Limitations (tex 844); Abstract | Numeric gate is in `V3_segmentation.py`/summary, not in `V3_DESIGN.md`; verify the script predates the run. Do not turn this into a U-Net paper. |
| **C7** | E9 is underpowered and cannot support an equivalence claim; stable rank, KTA and geometric difference explain the null. | `V3_quantum_diagnostics.py`; `E9_primary.json`; `V3_quantum_diagnostics.json` | Post hoc (v3) | complete | E9 MDE 0.119–0.147 at α=0.05; 0.147–0.182 at α=0.0125; 4/4 Holm p=1.00. Representative fold: quantum stable rank 1.044 vs RBF 1.007; KTA 0.0201 vs 0.0087; geometric difference 125.3 (range 125.0–135.7 across levels). Aggregate KTA 0.011–0.020; BA 0.608–0.617. Sources: `E9_primary.json:primary_family.tests[*]`; `V3_quantum_diagnostics.json:representative`,`e9_aggregate`. | No TOST/equivalence wording. Keep E9 in the main text as underpowered/inconclusive; diagnostics are descriptive. | "E9 is underpowered (MDE 0.119–0.182); the quantum kernel did not beat its RBF control; both kernels have stable rank near 1, low KTA, and a large geometric difference, which explains why extra kernel geometry did not improve accuracy." | "The quantum kernel is equivalent to RBF"; "no difference between quantum and classical"; "the quantum kernel has lower label alignment than RBF" (the representative KTA is higher); "quantum advantage." | §E9 (tex 784, 803, 825); Fig. quantum; Abstract; Limitations | Representative fold only for geometric diagnostics; quantum KTA > RBF KTA, so the null is not explained by lower alignment; no powered rerun. Do not promote E9. |
| **C8** | The HHL cost gap survives charging state preparation and readout. | `V3_hhl_cost.py`; `V3_hhl_cost.csv`, `V3_hhl_summary.json` | Post hoc (v3) | complete | Total/CG at c_prep=c_read=1: 6.55e3, 2.27e4, 6.22e5, 1.99e7 (32×32, κ 17.9–4019.5), 1.26e3 (128×128, κ 32.5). Across c_prep,c_read∈{0.1,1,10}: min 1241.3 (128×128, c=0.1), max 1.99e7; <20% change at 128×128. Sources: `V3_hhl_summary.json:summary[*].hhl_total_over_cg`; `V3_hhl_cost.csv:hhl_total_over_cg`. | Gap preserved. Report as a secondary gate-count proxy, not a runtime measurement and not a main contribution. | "Charging state preparation and readout leaves the HHL total proxy 1.3e3–2.0e7 times the CG work proxy across the prefactor grid; the gap is insensitive to the prefactor constants." | "HHL is faster/slower in runtime"; "the gap closes under plausible constants"; "quantum advantage in reconstruction." | §HHL (tex 809); Fig. quantum(c); Abstract; Limitations | CG side is hand-written at fixed tolerance, not an optimized classical baseline; prefactor grid only 0.1–10; no hardware or quantum reconstruction simulation. |
| **C9** | The v2 error audit is real and the paper can be shortened without losing evidence. | `report/V3_ERROR_AUDIT.md`; `.tex`; `make reproduce` | Editorial | complete (5/5 audited; layout moves unverified) | 5 items: cover date real (fix); noise-free SSIM sentence real (split 0.900/0.778 vs 0.951/0.840); benchmark numbers partly real (define); 52 vs 58 not an error; SMO 1e-2 vs 1e-3 cosmetic. Abstract 176 whitespace tokens (193 words with LaTeX markup expanded), under the 200-word limit in either count; `make reproduce` exists in `Makefile`. Sources: `V3_ERROR_AUDIT.md` table; `.tex` abstract. | Fix only verified errors; label the SMO difference cosmetic. | "The v3 audit corrected five presentation items; the SMO tolerance difference is cosmetic; the abstract is 176 whitespace tokens (193 words expanded)." | "The v2 numbers were wrong" (only specific items); "the SMO threshold change is scientific." | Appendix/errata; abstract; cover | C9's "move Table VIII to appendix; compress Section II/E8" is not verified in this audit; check before ship. |
| **N1** | TV regularization helps, but IRLS is not uniquely best; the ranking is operating-point dependent. | Synthesis of C1, C2, C4. | Pre-declared (v3), synthesis | complete | M2* leads all three metrics at R=2/6/8; at R=4 ADMM leads PSNR and ROI-NMSE, wavelet leads SSIM; PDHG never leads. Sources: `V3_collected.json:comparison_25db`; `v3_generated.tex` rows 12–15. | Use this as the central v3 claim; do not claim a universal winner. | "TV regularization helps, but IRLS is not uniquely best: M2* leads at R=2/6/8, matched-λ ADMM leads PSNR and ROI-NMSE at R=4, and wavelet-ℓ1 leads SSIM at R=4." | "M2/IRLS is the best TV solver"; "TV always wins"; "one method dominates all metrics." | Abstract; §V3 recon; Conclusion | Solver differences are descriptive, not tested; the R=4 reversal is one cell; do not over-generalize. |
| **P1** | v2 is not pre-registered; v3 is pre-declared only if `V3_DESIGN.md` was committed before the v3 runs. | `REVISION_LEDGER.md`; `results/env.json`; filesystem timestamps. | Editorial | complete (asserted; git unavailable) | Design creation 2026-12-06 12:32:50; first v3 output 12:48:30. Ledger records commit `264ed42...` at 12:32:54 +0530; `env.json:git_commit` repeats it. Sources: `REVISION_LEDGER.md` lines 71–74; `results/env.json:git_commit`. This checkout is not a git repo, so history is unverified. | State: v2 not pre-registered; v3 pre-declared relative to v3 runs, post hoc relative to v2. Do not say "pre-registered". | "The v3 design was committed before the v3 runs; v2 was not pre-registered; v3 is post hoc relative to v2." | "v2/v3 is pre-registered"; "the v3 design is an independent external registration." | Methods/Provenance (tex 851); Limitations | Git history unavailable in this checkout; if the tag/timestamp cannot be verified, write "asserted", not "verified". |
| **N4** | The evidence ceiling is about 9/10; a true 10 needs new patients or independent external data. | Editorial; no new data. | Editorial | complete (human-fixed) | No new cohort or external data in v3; all analyses reuse the same 150 patients/294 slices. Source: `E9_primary.json:cohort` (`n_patients=150`,`n_slices=294`). | Do not claim clinical utility, external validity, or a 10/10 contribution. | "Within this single cohort the evidence ceiling is about 9/10; a 10/10 claim requires new patients or independent external data." | "10/10"; "clinical utility"; "generalizes to other scanners/populations." | Discussion; Limitations | Reviewer may still ask for external validation; answer with the ceiling statement, not another analysis of the same 150 patients. |

---

## 3. Allowed-claim sentences and must-NOT-state list

### 3.1 The paper MAY state these (each traceable to a row)

1. "On all 79 `recon_eval` slices at 25 dB, the validation-selected M2* reaches 34.01/30.28/29.11/27.75 dB PSNR at R=2/4/6/8." **[C1]**
2. "M2* is the highest-mean-PSNR method at R=2/6/8; matched-λ ADMM is highest at R=4 (+0.48 dB); no method is universally best." **[C4, N1]**
3. "Wavelet-ℓ1 is 0.9–1.8 dB below M2* in PSNR at 25 dB and costs 607–800 matvecs at R≤8, but it has higher SSIM than M2* at R=4." **[C2]**
4. "Adding μ=1e-1 raises validation PSNR by 0.389/0.266 dB at R=2/4 (25 dB); extending the grid to 1e-0.5 and 1e0 lowers validation PSNR, so 1e-1 is an interior optimum of the extended grid." **[C3]**
5. "At R=12/16 the validation-selected K* is 0.67/0.76 dB above fixed K=3; K*=11/16 is later than K=3, so the fixed K=3 rule under-stops at high acceleration." **[C1b]**
6. "At R=12/16 balanced-accuracy differences versus original are within sampling error; all 95% CIs cover zero and the MDE is 0.075–0.119, so the null persists up to R=16 and the comparison is underpowered." **[C5]**
7. "At R=12/16 M1 is numerically indistinguishable from zero filling (PSNR difference <1e-4 dB)." **[C5b]**
8. "The segmentation pilot failed its pre-fixed stability gate (mean Dice 0.315, fold range 0.233); reconstructed-image Dice is not interpreted and ROI-NMSE remains the only fine-detail proxy." **[C6]**
9. "E9 is underpowered (MDE 0.119–0.182); the quantum kernel did not beat its RBF control, and both kernels have stable rank near 1, low KTA, and a large geometric difference." **[C7]**
10. "Charging state preparation and readout leaves the HHL total proxy 1.3e3–2.0e7 times the CG work proxy across the prefactor grid; this is a gate-count argument, not a runtime measurement." **[C8]**
11. "The v3 design was committed before the v3 runs; v2 was not pre-registered; v3 is post hoc relative to v2." **[P1]**
12. "Within this single cohort the evidence ceiling is about 9/10; a 10/10 claim requires new patients or independent external data." **[N4]**

### 3.2 The paper must NOT state these

1. "M2/IRLS is the best TV solver" or "M2 wins at every R." **[C4, N1]** — false at R=4.
2. "M2* always beats fixed 3/5." **[C1]** — false at R=4 (−0.056 dB).
3. "Early stopping does not transfer to R=12–16 / fixed K=3 is better at high R." **[C1b]** — false; K* is +0.67/+0.76 dB above K=3.
4. "μ=1e-1 removed the clipping." **[C3]** — the extended grid was run, and 10^-1 is interior to it; the accurate sentence is "interior optimum of the extended grid", not an unqualified "removed the clipping".
5. "High acceleration breaks the classification null" or "reconstruction improves classification at R=12/16." **[C5]** — CIs cover zero and M0 ≥ M2*.
6. "The segmentation task confirms/refutes fine-detail loss" or "Dice on reconstructions is X." **[C6]** — gate failed; reconstructed Dice was not interpreted.
7. "The quantum kernel is equivalent to RBF" or "no difference between quantum and classical." **[C7]** — no TOST; explicitly forbidden.
8. "The quantum kernel has lower label alignment than RBF." **[C7]** — the representative KTA is higher for quantum (0.0201 vs 0.0087); the null is about absolute alignment, not a quantum deficit.
9. "HHL is faster/slower in runtime." **[C8]** — gate-count proxy only.
10. "v2/v3 is pre-registered" or "the v3 design is independent external registration." **[P1]** — not true.
11. "Wavelet is competitive with M2* overall." **[C2]** — 0.9–1.8 dB below PSNR; SSIM only at R=4.
12. "10/10, clinical utility, or external validity." **[N4]** — not available from this cohort.

---

## 4. What the runs changed vs the pre-run design

1. **The central claim became operating-point dependent.** The pre-run design allowed for this (C2/C4 gate: "if the ranking reverses, report the full set"). It did: M2* leads PSNR and ROI-NMSE at R=2/6/8, ADMM leads both at R=4, and wavelet leads SSIM at R=4. The defensible synthesis is N1, not "M2 is best".
2. **The six-slice D7b result did not generalize.** D7b had ADMM/PDHG above M2 at R=4 on six slices; the 79-slice run keeps ADMM above M2 at R=4 but puts M2* above ADMM at R=2/6/8. The six-slice ranking was a small-sample artifact in both directions.
3. **M2* selection is real but cell-dependent.** K*=1/15/3/5/11/16. The gain vs the 30-iteration endpoint is +0.18/+0.00/+0.53/+0.26/+0.04/+0.00 dB. The gain vs fixed K=3 is **negative at R=4** (−0.056 dB) and large at R=12/16 (+0.67/+0.76 dB). "Early stopping always helps" is false; "the fixed K=3 rule under-stops at high R" is true, but the optimum there is K=11/16, not an early stop.
4. **The two largest validation spikes are suspect.** R=4 25 dB K=15 (30.397 dB) is followed by a 1.1 dB drop at K=16, and its eval Δ vs K=30 is +0.00005 dB. R=8 noise-free K=18 (28.918 dB) has eval Δ vs K=30 of +0.000015 dB. Both spikes coincide with `converged_rate` rising (0.924 and 0.861 at the selected K), so early-converging slices dropping out of the validation mean is a plausible explanation. The real, eval-confirmed gains are at R=2/R=6/R=8 25 dB (+0.18/+0.53/+0.26 dB); the dropout explanation is specific to the R=4 and R=8-noise-free spikes.
5. **C3 is resolved by one extension.** μ=0.1 is selected at R=2/R=4 25 dB (+0.389/+0.266 dB validation). Extending once to 10^-0.5 and 10^0 lowers validation PSNR (33.47/33.16 dB at R=2 and 29.67/29.34 dB at R=4), so 10^-1 is an interior optimum of the extended grid. The design's "extend once more" step is implemented in `V3_mu_extension.py` and wired into `make reproduce-v3`. Caveat: λ was held at 0.01, so this is not a joint λ–μ optimum.
6. **C5 is a null, not a break.** All high-R CIs cover zero; MDE 0.075–0.119. The point estimates are positive, but M0 ≥ M2*, so there is no fidelity dose-response. The null persists to R=16 and is underpowered.
7. **C6 is a no-go.** The segmentation gate failed on original images (Dice 0.315, range 0.233), so reconstructed Dice was never interpreted. ROI-NMSE is the only fine-detail proxy. This is a clean fallback, not a failed paper.
8. **C7/C8 are honest negatives with better explanations.** Quantum: stable rank ~1.04, KTA ~0.02, geometric difference 125–136; no equivalence. HHL: charging prep/readout leaves a 1.3e3–2.0e7 gap; gate-count only.

**Guardrail.** If a later check makes high-R or Dice degrade, the paper becomes "fidelity matters only beyond a task-dependent threshold" — a better paper, not a failed one. Do not force the null to survive or force a break.

---

## 5. Phase status checklist

Phases are the merged-plan execution order fixed by the human. There is no separate phase document; this table is the working checklist.

| Phase | State | Evidence | Next action |
| --- | --- | --- | --- |
| **0 — Design and claim matrix** | done | `V3_DESIGN.md`; ledger commit `264ed42...`; design creation 12:32:50. | None. Keep the provenance caveat (git unavailable in this checkout). |
| **1 — Reconstruction runs (M2 tune, wavelet, M2*, matched)** | done | `V3_m2_tuning.csv`, `V3_wavelet_summary.json`, `V3_m2star_summary.json`, `V3_matched_summary.json`. | Decide C3: run one μ extension (0.3/1.0) or soften "removed clipping". |
| **2 — High-R recon and classification** | done | `V3_highR_recon.csv`, `V3_highR_classification_summary.csv`. | None; report as exploratory/underpowered. |
| **3 — Segmentation pilot** | **no-go** | `V3_segmentation_pilot.json:gate.passed=false`. | Keep ROI-NMSE; do not train further; do not add a U-Net section. |
| **4 — Quantum diagnostics and HHL** | done | `V3_quantum_diagnostics.json`, `V3_hhl_summary.json`, `V3_hhl_cost.csv`. | Keep E9 as underpowered/inconclusive with the explicit no-equivalence sentence; do not promote it. |
| **5 — Ship (paper-v3)** | **done in this revision** | `paper-v3` was tagged at `f52b820` before the two text defects were fixed; v3.1 fixed them and tagged `paper-v3.1`; v3.2 fixed the remaining wording and release-provenance items and tagged `paper-v3.2`. | None. Keep `paper-v3` and `paper-v3.1` for provenance and use `paper-v3.2` as the current artifact. |

---

## 6. Open items and risks (ranked)

1. **C3 — resolved.** The extension was run (`V3_mu_extension.csv`): μ=10^-0.5 and 10^0 both lower validation PSNR, so 10^-1 is an interior optimum of the extended grid. The paper reports that, not "removed the clipping".
2. **R=12/16 contradiction — resolved.** Line 619 now states that $K^*$ is 0.67/0.76 dB above fixed K=3 at R=12/16.
3. **Aggregation mismatch — resolved.** The mixed patient-level/slice-level sentence is gone; the text reports validation gains and the 30-iteration endpoints separately.
4. **K* selection is noisy and rule-deviant.** The implemented `select_k` is a 0.01 dB tolerance band, not the design's "top two" tie-break; the R=4 K=15 and R=8-noise-free K=18 spikes may be slice-dropout artifacts. Do not call K* "robust"; the eval confirms no gain at R=4.
5. **High-R is underpowered and not dose-responsive.** MDE 0.075–0.119, all CIs cover zero, M0 ≥ M2*. Report the null as "persists to R=16, underpowered", not as a benefit or a break.
6. **Segmentation is a no-go.** Do not interpret reconstructed Dice and do not let the pilot grow into a U-Net paper. ROI-NMSE is the fallback.
7. **Quantum wording.** No TOST/equivalence. The representative quantum KTA is *higher* than RBF, so do not say the quantum kernel has lower alignment. Say both are low in absolute terms.
8. **HHL is a gate-count proxy.** No runtime claim; the gap is depth-dominated and survives the 0.1–10 prefactor grid. Keep the "not a speedup" caveat.
9. **Provenance.** v2 is not pre-registered; v3 is pre-declared only relative to its own run. Git history is available and the design commit `264ed42` is verified in it, but v2 was never externally registered, so the v3 analyses remain post hoc relative to v2.
10. **Don't let each thread grow.** Wavelet, ADMM/PDHG, high-R, segmentation, quantum, HHL, and F1 are now closed. New patients or external data are the only route to a 10/10; another analysis of the same 150 patients is not.

---

## 7. Inconsistencies flagged across the v3 files

| # | Where | What disagrees | Severity | Action |
| --- | --- | --- | --- | --- |
| 1 | `V3_DESIGN.md` vs `V3_m2star_summary.json` vs `V3_recon.py:select_k` | Design says "tie-break toward the smaller K if the top two means are within 0.01 dB"; the summary says "smallest K within 0.01 dB"; the code picks the smallest K with mean ≥ max − 0.01. At R=12/16 noise-free this gives K=15/23, not the literal top-two K=18/29. | High (pre-declaration integrity) | Disclosed in the methods (tex 454: "ties within 0.01 dB broken toward the smaller $K$"), which matches the implemented rule; the design text is a subset of it. Metric effect is <0.01 dB. |
| 2 | `V3_DESIGN.md` C3 vs `D2_summary.json` / `tune_cell` | Design says "extend once more if 1e-1 is still an edge"; D2 flags `mu_at_upper_edge=true` at R=2/R=4 25 dB; at the time, no μ>0.1 had been run and `tune_cell` extends λ only. | High (claim overreach) | Fixed: extension run (`V3_mu_extension.csv`); text now says "interior optimum of the extended grid". |
| 3 | `.tex` line 619 vs `.tex` line 456 and data | "does not transfer to R=12–16, where fixed K=3 is better" vs "K* is 0.67 and 0.76 dB above fixed K=3". Data: K* is better. | High (factual contradiction) | Fixed: line 619 now states $K^*$ is 0.67/0.76 dB above fixed $K=3$. |
| 4 | `.tex` line 456 vs `e1_summary.csv` / `V3_m2star_summary.json` | "33.51→33.83" and "30.07→30.28" mix patient-level old means (33.509/30.075) with slice-level new means (33.828/30.277). Slice-level old means are 33.477/30.038, so the gains are +0.351/+0.240 dB, not +0.32/+0.21. | Medium (traceability) | Fixed: mixed aggregation removed; validation gains and the 30-iteration endpoints are reported separately. |
| 5 | `.tex` line 456 | "The gain is ... concentrated at R=2 and R=6" omits R=8, where Δ vs K=30 is +0.258 dB. | Medium (omission) | Fixed: R=8 added to the concentration list. |
| 6 | `V3_matched_tuning.csv:split` | The file labels all tuning rows `recon_eval`, but there are only 30 unique slices (the `recon_val` set) and the script computes on `val`. `matched_one` hardcodes `split="recon_eval"` and `rows.extend(out)` ran before `d["split"]="recon_val"`. | Medium (metadata) | Fixed in code for v3.2: the tuning rows are relabelled `recon_val` before they are collected. The committed v3.1 CSV keeps the old label and is disclosed here; numbers are unaffected. |
| 7 | `V3_wavelet_summary.json:lambda_grid` vs `best` | The declared grid is 1e-4 to 1e0, but the best λ at R=16 25 dB is 3.16e-5, and several noise-free cells are below 1e-4. Edge extension is allowed, but the `lambda_grid` metadata is stale. | Low (documentation) | Accepted for v3.1: the paper does not quote the wavelet grid, so no reader-facing claim depends on it; the stale metadata is recorded here. |
| 8 | `REVISION_LEDGER.md` vs `V3_DESIGN.md` | Ledger says "Everything in this section is post hoc or exploratory"; design labels C1–C4 "Pre-declared (v3)". | Low (tier wording) | State the referent: pre-declared relative to v3, post hoc relative to v2. |
| 9 | `.tex` line 460 vs `V3_m2star_summary.json` | "19–177 matvecs" is scoped to R≤8; at R=12/16 M2* uses 1252/1863 matvecs vs wavelet 781/800, so the cost advantage reverses. | Low (scope) | Accepted for v3.1: the sentence sits in the R=2–8 comparison, where the 19–177 range applies, and the high-R table reports its own matvecs. |
| 10 | `V3_hhl_summary.json` conclusion vs its `summary` array | The conclusion says "in every prefactor cell reported", but the JSON `summary` only contains the c=1 baseline rows; the prefactor grid is in `V3_hhl_cost.csv`. | Low (source clarity) | Fixed: the text cites `V3_hhl_cost.csv` for the grid claim. |
| 11 | `V3_DESIGN.md` C4 vs `V3_matched_summary.json` | Design says "For each R at 25 dB"; matched solvers were run at R=2/4/6/8 only, not R=12/16. | Low (scope) | Accepted for v3.1: the matched comparison is presented in the R=2–8 table; the high-R paragraph reports PSNR only and labels those cells exploratory. |
| 12 | `V3_DESIGN.md` C5 vs `V3_highR_classification_summary.json` | Design says "run the E4 patient-disjoint classifier"; the run is Protocol A only, no Protocol B. | Low (scope) | Fixed: the high-R paragraph now says "Protocol A". |

---

## 8. Bottom line

The v3 revision can honestly claim: **tuned TV is competitive and often the best PSNR/ROI method, but it is not universally best; the fixed K=3 rule under-stops at high acceleration; wavelet-ℓ1 is a fair but lower-PSNR baseline; the classification null persists to R=16 and is underpowered; the segmentation pilot is a no-go; E9 is underpowered with no equivalence claim; and the HHL gap survives prep/readout as a gate-count argument.** The μ grid was extended once and 10^-1 remains optimal, so the low-R tuning claim is now supported rather than assumed. That is a coherent 9/10 paper. A 10/10 requires new patients or independent external data, not another run on the same 150.

## 9. Post-matrix fixes (paper-v3.1 and paper-v3.2)

This section records what changed after the first draft of this matrix. `paper-v3` (`f52b820`) and `paper-v3.1` (`fb10b90`) are kept for provenance; the current artifact is `paper-v3.2`.

| Fix | File | Evidence |
| --- | --- | --- |
| μ edge extension run; text now says "interior optimum of the extended grid" | `report/CG_Lens_Project_Report.tex` (§V3 recon); `results/followup/V3_mu_extension.csv` | μ=0.1 beats 10^-0.5 and 10^0 at both affected cells |
| R=12/16 contradiction removed | `report/CG_Lens_Project_Report.tex` (line 619) | `V3_collected.json:m2star[*].delta_vs_k3` |
| Patient-level vs slice-level aggregation mix removed | `report/CG_Lens_Project_Report.tex` (§V3 recon) | `V3_m2_tuning.csv`, `V3_m2star.csv` |
| R=8 added to the concentration list | `report/CG_Lens_Project_Report.tex` (§V3 recon) | `V3_collected.json:m2star[*].delta_vs_30` |
| Abstract word count corrected to 176 tokens (193 words with LaTeX expanded) | this file; `report/REVISION_LEDGER.md` | `CG_Lens_Project_Report.tex` abstract |
| Provenance caveat corrected (the checkout is a git repo) | this file | `git log`, `git tag` |
| μ extension script added to the reproduce path | `scripts/followup/V3_mu_extension.py`, `Makefile` | `make reproduce-v3` |
| High-R classifier protocol made explicit ("Protocol A") | `report/CG_Lens_Project_Report.tex` (§high-R) | `V3_highR_classification_summary.json` |
| PDF and DOCX rebuilt from the corrected source | `report/CG_Lens_Project_Report.pdf`, `.docx` | Tectonic 0.17.0 (22 pp), pandoc 3.14 |
| `make_docx.py` made portable (temp path, UTF-8, cwd) | `report/make_docx.py` | DOCX embeds 12 figures and 17 tables |

### v3.2 wording and release hygiene

| Fix | File | Evidence |
| --- | --- | --- |
| "Early stopping matters most at high R" corrected: the fixed K=3 rule under-stops; K*=11/16 is later than K=3 | `report/CG_Lens_Project_Report.tex` (§V3 recon, sensitivity table, solver budgets); this file | `V3_collected.json:m2star[*].delta_vs_k3` |
| Wavelet-ℓ1 R=4 SSIM win stated in the main solver paragraph | `report/CG_Lens_Project_Report.tex` (§V3 recon) | `v3_generated.tex`: 0.863 vs 0.844 |
| High-R wavelet gap scoped to R=12/16 (2.4/2.3 dB), not the R≤8 0.9 dB minimum | `report/CG_Lens_Project_Report.tex` (§high-R) | `v3_generated.tex` high-R table |
| Allowed-claim §3.1 items 4–5 synced with the corrected C3/C1b rows | this file | C3, C1b |
| Matched-tuning split label fixed in code | `scripts/followup/V3_recon.py` | `tune_matched_cell` |
| README version table, bundle fetch command, and stale "final" wording corrected | `README.md` | `git bundle list-heads` |
| v1/v2/v3 tags published; v3.2 tag and bundle created | git tags; `report/V3_RELEASE.md` | `git ls-remote --tags` |
| Table-regeneration check added to CI | `.github/workflows/tests.yml`, `Makefile` | `make reproduce-tables` |
