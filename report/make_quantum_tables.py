"""Emit the LaTeX bodies of the quantum tables from the committed result files.

The report is the canonical source and keeps its tables inline, so this script
prints the tabular bodies (and the numbers used in the prose) rather than
writing files that the paper would ``\\input``.  Run it after any E9/E10/E11
refresh and paste the output into ``report/CG_Lens_Project_Report.tex``.

Usage: ``python report/make_quantum_tables.py [primary|explore|kernel|qft|hhl|prose]``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

R_ = config.RESULTS_DIR


def f3(x: float) -> str:
    return f"{x:.3f}"


def ci(lo: float, hi: float) -> str:
    return f"[{lo:.3f}, {hi:.3f}]"


def primary() -> str:
    p = json.loads((R_ / "E9_primary.json").read_text())
    cells = {(c["level"], c["model"]): c for c in p["cell_table"]}
    names = {"original": "Original", "M0_R4_SNR25": "M0", "M1_R4_SNR25": "M1", "M2_R4_SNR25": "M2"}
    lines = []
    for t in p["primary_family"]["tests"]:
        lv = t["level"]
        q, r = cells[(lv, "qsvm")], cells[(lv, "rbf")]
        lines.append(
            f"{names[lv]} & {f3(q['mean_ba'])} {ci(q['ci_lo'], q['ci_hi'])} & "
            f"{f3(r['mean_ba'])} {ci(r['ci_lo'], r['ci_hi'])} & "
            f"{t['mean_diff_folds']:+.3f} {ci(t['ci_lo'], t['ci_hi'])} & "
            f"{t['p_holm']:.2f} & {t['mde_alpha_0_05']:.3f} & {t['mde_alpha_0_0125']:.3f} \\\\")
    return "\n".join(lines)


def explore() -> str:
    s = pd.read_csv(R_ / "E9_exploratory.csv")
    rows = [
        ("X1, $q=4$", "X1", 4.0),
        ("X1, $q=6$", "X1", 6.0),
        ("X2, $L=1$", "X2", 8.0),
        ("X3, product", "X3", 8.0),
        ("X4, linear", "X4", 8.0),
        ("X5, $R=8$", "X5", 8.0),
        ("X6, no noise", "X6", 8.0),
        ("X7, Protocol B", "X7", 8.0),
    ]
    lines = []
    for name, rid, q in rows:
        d = s[(s.run_id == rid) & (s.q == q)]
        if d.empty:
            continue
        ba = d.mean_ba.mean()
        if rid == "X4":
            lines.append(f"{name} & {f3(ba)} & -- & -- \\\\")
            continue
        rbf = d[d.model == "rbf"] if (d.model == "rbf").any() else None
        # the paired control is stored as a separate row with model='rbf'
        diffs = d[d.model == "qsvm"].diff_mean
        lines.append(
            f"{name} & {f3(ba)} & {diffs.mean():+.3f} & "
            f"[{diffs.min():+.3f}, {diffs.max():+.3f}] \\\\")
    return "\n".join(lines)


def shots() -> str:
    s = pd.read_csv(R_ / "E9_exploratory.csv")
    x8 = s[s.run_id == "X8"]
    lines = []
    for S in (1000, 10000):
        for variant in ("raw", "psd_project"):
            d = x8[(x8.S == S) & (x8.variant == variant)]
            qp = d[d.solver == "qp"]
            smo = d[d.solver == "smo"]
            lines.append(
                f"{S} & {variant.replace('_', ' ')} & {f3(qp.mean_ba.mean())} & "
                f"{f3(smo.mean_ba.mean())} & {int(qp.n_failed.sum())} & {int(smo.n_failed.sum())} \\\\")
    return "\n".join(lines)


def kernel() -> str:
    d = json.loads((R_ / "E9_diagnostics.json").read_text())
    rows = [r for r in d["x11_summary"] if r["level"] == "original"]
    rows = sorted(rows, key=lambda r: int(r["q"]))
    return "\n".join(
        f"{int(r['q'])} & {r['effective_rank_mean']:.2f} & {r['offdiag_mean']:.3f} & "
        f"{r['kta_mean']:.3f} & {r['ba_mean']:.3f} \\\\" for r in rows)


def qft() -> str:
    d = json.loads((R_ / "E10_qft.json").read_text())
    v = d["verification"]
    keep = [r for r in v["rows"] if r["check"] in
            ("qft_matrix_n7", "inverse_roundtrip_n7", "fft2_agreement_128x128", "fft2_roundtrip_128x128")]
    names = {"qft_matrix_n7": "Circuit vs $7$-qubit DFT matrix",
             "inverse_roundtrip_n7": "QFT then inverse QFT ($7$ qubits)",
             "fft2_agreement_128x128": "Circuit vs \\texttt{fft2}, $128\\times128$",
             "fft2_roundtrip_128x128": "2-D round trip, $128\\times128$"}
    return "\n".join(f"{names[r['check']]} & {r['max_abs_error']:.1e} \\\\" for r in keep)


def hhl() -> str:
    d = json.loads((R_ / "E11_hhl.json").read_text())
    names = {"exact-spectrum": "Exact-spectrum $4\\times4$", "generic": "Generic $4\\times4$"}
    return "\n".join(
        f"{names[t['system']]} & {t['n_clock']} & {t['n_qubits']} & "
        f"{t['success_probability']:.3f} & {t['fidelity_vs_exact']:.4f} & {t['relative_error']:.4f} \\\\"
        for t in d["toy"])


def prose() -> str:
    p = json.loads((R_ / "E9_primary.json").read_text())
    e10 = json.loads((R_ / "E10_qft.json").read_text())
    e11 = json.loads((R_ / "E11_hhl.json").read_text())
    out = []
    for t in p["primary_family"]["tests"]:
        out.append(f"{t['level']}: d={t['mean_diff_folds']:+.4f} ci=[{t['ci_lo']:+.4f},{t['ci_hi']:+.4f}] "
                   f"p_nb={t['p_nb']:.3f} p_holm={t['p_holm']:.3f} mde05={t['mde_alpha_0_05']:.3f} "
                   f"mde0125={t['mde_alpha_0_0125']:.3f}")
    out.append("tuning: " + json.dumps(p["tuning_summary"]))
    out.append("postselect: " + ", ".join(f"R={r['R']} p={r['success_prob_mean']:.3f}+-{r['success_prob_sd']:.3f}"
                                          for r in e10["postselection"]))
    out.append("shots: " + ", ".join(f"S={r['S']} psnr={r['mean']:.2f}" for r in e10["shots"]["summary"]))
    out.append("cost: " + ", ".join(f"{r['operator']} kappa={r['kappa']:.1f} iters={r['cg_iters']} "
                                    f"ratio={r['hhl_over_cg']:.1f}" for r in e11["rows"]))
    return "\n".join(out)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "prose"
    print({"primary": primary, "explore": explore, "shots": shots, "kernel": kernel,
           "qft": qft, "hhl": hhl, "prose": prose}[which]())
