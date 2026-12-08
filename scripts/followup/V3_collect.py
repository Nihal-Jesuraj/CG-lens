"""Collect v3 follow-up outputs into the numbers used by the manuscript.

Read-only.  Writes ``results/followup/V3_collected.json`` and prints four
compact tables:

1. M2* gate: selected K per (R, SNR), validation PSNR, and evaluation change
   against the 30-iteration endpoint and against fixed 3/5.
2. 25 dB reconstruction comparison at R = 2, 4, 6, 8: M2 (30), M2* (K*),
   wavelet-l1, matched-lambda ADMM and PDHG.
3. High acceleration R = 12, 16: M0/M1/M2*/wavelet PSNR, SSIM, ROI-NMSE.
4. Quantum/HHL one-line summaries from the v3 JSON files.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config

OUT = config.RESULTS_DIR / "followup"


def _read_json(name: str):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else None


def _snr_label(s) -> str:
    return "inf" if str(s) == "inf" else str(float(s))


def m2star_gate():
    """M2* gate, preferring the V4 corrected padded-mean selection."""
    ev = pd.read_csv(OUT / "V3_m2star.csv")
    corr = OUT / "V4_m2star_corrected.csv"
    krob = _read_json("V4_kstar_robustness.json")
    out = []
    if corr.exists() and krob:
        ce = pd.read_csv(corr)
        for R in sorted(ce.R.unique()):
            rec = krob["summary"][f"R{int(R)}"]
            K = int(rec["full_K"])
            sub = ce[(ce.R == R) & (pd.to_numeric(ce.snr, errors="coerce") == 25.0)]
            full = ev[(ev.R == R) & (pd.to_numeric(ev.snr, errors="coerce") == 25.0) & (ev.outer_cap == 30)]
            k3 = ev[(ev.R == R) & (pd.to_numeric(ev.snr, errors="coerce") == 25.0) & (ev.outer_cap == 3)]
            k5 = ev[(ev.R == R) & (pd.to_numeric(ev.snr, errors="coerce") == 25.0) & (ev.outer_cap == 5)]
            out.append(
                dict(
                    R=int(R),
                    snr="25.0",
                    K=K,
                    frozen_K=int(rec["frozen_K"]),
                    val_psnr=float(rec["full_psnr"]),
                    corrected_minus_frozen_val=float(rec["corrected_minus_frozen_psnr"]),
                    eval_psnr=float(sub.psnr.mean()),
                    delta_vs_30=float(sub.psnr.mean() - full.psnr.mean()) if len(full) else float("nan"),
                    delta_vs_k3=float(sub.psnr.mean() - k3.psnr.mean()) if len(k3) else float("nan"),
                    delta_vs_k5=float(sub.psnr.mean() - k5.psnr.mean()) if len(k5) else float("nan"),
                    ssim=float(sub.ssim.mean()),
                    roi_nmse=float(sub.roi_nmse.mean()),
                    matvecs=float(sub.matvecs.mean()),
                    wall_s=float(sub.wall_s.mean()),
                )
            )
        # Preserve the noise-free rows from the v3 gate (no corrected rerun).
        sel = pd.read_csv(OUT / "V3_m2star_selection.csv")
        for _, r in sel[sel.selected].iterrows():
            snr = str(r.snr)
            if snr == "25.0":
                continue
            R, K = int(r.R), int(r.K)
            sub = ev[(ev.R == R) & (ev.snr.astype(str) == snr) & (ev.outer_cap == K)]
            full = ev[(ev.R == R) & (ev.snr.astype(str) == snr) & (ev.outer_cap == 30)]
            k3 = ev[(ev.R == R) & (ev.snr.astype(str) == snr) & (ev.outer_cap == 3)]
            k5 = ev[(ev.R == R) & (ev.snr.astype(str) == snr) & (ev.outer_cap == 5)]
            out.append(
                dict(
                    R=R, snr=snr, K=K, frozen_K=K, val_psnr=float(r.val_psnr_mean),
                    corrected_minus_frozen_val=0.0,
                    eval_psnr=float(sub.psnr.mean()),
                    delta_vs_30=float(sub.psnr.mean() - full.psnr.mean()) if len(full) else float("nan"),
                    delta_vs_k3=float(sub.psnr.mean() - k3.psnr.mean()) if len(k3) else float("nan"),
                    delta_vs_k5=float(sub.psnr.mean() - k5.psnr.mean()) if len(k5) else float("nan"),
                    ssim=float(sub.ssim.mean()), roi_nmse=float(sub.roi_nmse.mean()),
                    matvecs=float(sub.matvecs.mean()), wall_s=float(sub.wall_s.mean()),
                )
            )
        return out

    sel = pd.read_csv(OUT / "V3_m2star_selection.csv")
    rows = sel[sel.selected].copy()
    for _, r in rows.iterrows():
        R, snr, K = int(r.R), r.snr, int(r.K)
        sub = ev[(ev.R == R) & (ev.snr.astype(str) == str(snr))]
        best = sub[sub.outer_cap == K]
        full = sub[sub.outer_cap == 30]
        k3 = sub[sub.outer_cap == 3]
        k5 = sub[sub.outer_cap == 5]
        out.append(
            dict(
                R=R, snr=_snr_label(snr), K=K, frozen_K=K, val_psnr=float(r.val_psnr_mean),
                corrected_minus_frozen_val=0.0,
                eval_psnr=float(best.psnr.mean()),
                delta_vs_30=float(best.psnr.mean() - full.psnr.mean()) if len(full) else float("nan"),
                delta_vs_k3=float(best.psnr.mean() - k3.psnr.mean()) if len(k3) else float("nan"),
                delta_vs_k5=float(best.psnr.mean() - k5.psnr.mean()) if len(k5) else float("nan"),
                ssim=float(best.ssim.mean()), roi_nmse=float(best.roi_nmse.mean()),
                matvecs=float(best.matvecs.mean()), wall_s=float(best.wall_s.mean()),
            )
        )
    return out


def joint_gate():
    """Joint lambda--mu--K operating point from v4.1 (post hoc).

    The selection rule was committed in ``V4_1_DESIGN.md`` (4a61ec3) before the
    grid run.  The old v3/v4 points are kept separately for the operating-point
    comparison.
    """
    ev = OUT / "V4_1_m2star_eval.csv"
    summ = _read_json("V4_1_summary.json")
    if not ev.exists() or not summ:
        return []
    d = pd.read_csv(ev)
    out = []
    for R in sorted(d.R.unique()):
        rec = (summ.get("summary") or {}).get(f"R{int(R)}")
        if not rec:
            continue
        sub = d[(d.R == R) & (pd.to_numeric(d.snr, errors="coerce") == 25.0)]
        if not len(sub):
            continue
        out.append(
            dict(
                R=int(R), snr="25.0", K=int(rec["K"]), lam=float(rec["lam"]), mu=float(rec["mu"]),
                val_psnr=float(rec["val_psnr"]), eval_psnr=float(sub.psnr.mean()),
                ssim=float(sub.ssim.mean()), roi_nmse=float(sub.roi_nmse.mean()),
                matvecs=float(sub.matvecs.mean()), wall_s=float(sub.wall_s.mean()),
                delta_vs_30=float("nan"), delta_vs_k3=float("nan"), delta_vs_k5=float("nan"),
            )
        )
    return out


def main_table(m2star=None):
    m2 = {r["R"]: r for r in (m2star if m2star is not None else m2star_gate()) if r["snr"] == "25.0"}
    wav = pd.read_csv(OUT / "V3_wavelet.csv")
    wav = wav[wav.snr == 25.0]
    wsp = {int(r.R): r for _, r in wav.groupby("R", as_index=False).mean(numeric_only=True).iterrows()}
    mat = _read_json("V3_matched_summary.json")
    madm = {int(r["R"]): r for r in (mat or {}).get("summary", []) if r.get("solver") == "ADMM" and float(r.get("snr", 0)) == 25.0}
    mpdh = {int(r["R"]): r for r in (mat or {}).get("summary", []) if r.get("solver") == "PDHG" and float(r.get("snr", 0)) == 25.0}
    out = []
    for R in [2, 4, 6, 8]:
        m = m2.get(R)
        w = wsp.get(R)
        a = madm.get(R)
        p = mpdh.get(R)
        out.append(
            dict(
                R=R,
                K=m["K"] if m else None,
                m2star_psnr=m["eval_psnr"] if m else None,
                m2star_ssim=m["ssim"] if m else None,
                m2star_roi=m["roi_nmse"] if m else None,
                m2star_delta_vs_30=m["delta_vs_30"] if m else None,
                m2star_matvecs=m["matvecs"] if m else None,
                wavelet_psnr=float(w["psnr"]) if w is not None else None,
                wavelet_ssim=float(w["ssim"]) if w is not None else None,
                wavelet_roi=float(w["roi_nmse"]) if w is not None else None,
                wavelet_matvecs=float(w["matvecs"]) if w is not None else None,
                admm_psnr=float(a["psnr_mean"]) if a else None,
                admm_ssim=float(a["ssim_mean"]) if a else None,
                admm_roi=float(a["roi_nmse_mean"]) if a else None,
                admm_wall=float(a["wall_s_mean"]) if a else None,
                pdhg_psnr=float(p["psnr_mean"]) if p else None,
                pdhg_ssim=float(p["ssim_mean"]) if p else None,
                pdhg_roi=float(p["roi_nmse_mean"]) if p else None,
                pdhg_wall=float(p["wall_s_mean"]) if p else None,
            )
        )
    return out


def high_r_table():
    p = OUT / "V3_highR_recon.csv"
    if not p.exists():
        return []
    d = pd.read_csv(p)
    d = d[d.snr == 25.0]
    return (
        d.groupby(["R", "method"], as_index=False)
        .agg(n=("slice_index", "count"), psnr=("psnr", "mean"), ssim=("ssim", "mean"),
             roi_nmse=("roi_nmse", "mean"), matvecs=("matvecs", "mean"), wall_s=("wall_s", "mean"))
        .to_dict("records")
    )


def main():
    joint = joint_gate()
    old = m2star_gate()
    # The 25 dB cells use the joint v4.1 point; the noise-free cells have no
    # v4.1 rerun and keep their v3 selection.
    m2star = joint + [r for r in old if r["snr"] != "25.0"]
    inf_path = OUT / "V4_1_inference.csv"
    inf = pd.read_csv(inf_path) if inf_path.exists() else None
    if inf is not None and "operating_point" in inf:
        inf = inf[inf.operating_point == "v4.1_joint"]
    ops = OUT / "V4_1_operating_points.csv"
    doc = dict(
        design="V4_1_DESIGN.md (joint rule, commit 4a61ec3) and V3_DESIGN.md",
        status="post hoc / exploratory (joint rule committed before the grid run; correction after the v3/v4 results)",
        m2star=m2star,
        comparison_25db=main_table(m2star),
        high_r=high_r_table(),
        quantum=_read_json("V3_quantum_diagnostics.json"),
        hhl=_read_json("V3_hhl_summary.json"),
        classification=_read_json("V3_highR_classification_summary.json"),
        segmentation=_read_json("V3_segmentation_pilot.json"),
        mu_extension=_read_json("V3_mu_extension_summary.json"),
        inference=(inf.to_dict("records") if inf is not None and len(inf) else None),
        operating_inference=(pd.read_csv(inf_path).to_dict("records") if inf_path.exists() else None),
        operating_points=(pd.read_csv(ops).to_dict("records") if ops.exists() else None),
        joint_summary=_read_json("V4_1_summary.json"),
        kstar=_read_json("V4_kstar_robustness.json"),
        joint=_read_json("V3_joint_summary.json"),
        high_r_matched=_read_json("V3_matched_highR_summary.json"),
    )
    (OUT / "V3_collected.json").write_text(json.dumps(doc, indent=1))

    print("M2* selection (25 dB)")
    print(pd.DataFrame([r for r in doc["m2star"] if r["snr"] == "25.0"]).to_string(index=False))
    print("\n25 dB comparison")
    print(pd.DataFrame(doc["comparison_25db"]).to_string(index=False))
    print("\nHigh R")
    print(pd.DataFrame(doc["high_r"]).to_string(index=False))
    q = doc["quantum"]
    if q:
        print("\nQuantum diagnostics (15 fold-runs)")
        if "aggregate_15" in q:
            print(pd.DataFrame(q["aggregate_15"])[["level", "n_folds", "quantum_stable_rank_mean", "rbf_stable_rank_mean", "quantum_kta_mean", "rbf_kta_mean", "geometric_difference_mean"]].to_string(index=False))
        else:
            print(pd.DataFrame(q["representative"])[["level", "quantum_stable_rank", "rbf_stable_rank", "quantum_kta", "rbf_kta", "geometric_difference"]].to_string(index=False))
    h = doc["hhl"]
    if h:
        print("\nHHL totals")
        print(pd.DataFrame(h["summary"])[["operator", "hhl_total_over_cg", "hhl_total_vt_over_cg"]].to_string(index=False))
    inf = doc.get("inference")
    if inf:
        t = pd.DataFrame(inf)
        t = t[(t.metric == "psnr") & (t.R.isin([2, 4, 6, 8]))]
        print("\nPaired PSNR differences (M2* minus comparator)")
        print(t[["R", "B", "mean_diff", "ci_lo", "ci_hi", "p_holm", "significant"]].to_string(index=False))
    ks = doc.get("kstar")
    if ks:
        print("\nK* robustness")
        for k, v in ks["summary"].items():
            print(k, "corrected", v["full_K"], "frozen", v["frozen_K"],
                  "delta_val", round(v["corrected_minus_frozen_psnr"], 4),
                  "boot", v["boot_K_mode"], "lopo", v["lopo_K_mode"])
    m = doc["mu_extension"]
    if m:
        print("\nMu extension")
        print(pd.DataFrame(m["summary"])[["R", "snr", "best_mu", "delta_vs_1e_1"]].to_string(index=False))


if __name__ == "__main__":
    main()
