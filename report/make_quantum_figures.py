"""Figure 12: the three quantum checks in one three-panel row.

(a) E9b: balanced accuracy against the number of qubits ``q`` (ZZ map, L=2,
    descriptive means over the four levels; the band is the min--max across
    levels).  The kernel-geometry quantities live in the appendix table.
(b) E10: postselection success probability ``||Ax||^2/||x||^2`` against ``R``
    on the 294 cohort slices, with the ``1/R`` pixel fraction as a reference.
(c) E11: the HHL circuit-depth proxy divided by the CG work proxy, on a log
    axis, for the five committed condition-number rows.

Every number is read from a committed results file; nothing is recomputed here.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

R_ = config.RESULTS_DIR
OUT = Path(__file__).resolve().parent / "figures"
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300, "font.size": 7.5,
    "axes.grid": False, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})
BLUE, RED, GREY = "#1f77b4", "#d62728", "#7f7f7f"


def panel_a(ax):
    s = pd.read_csv(R_ / "E9_exploratory.csv")
    x11 = s[s.run_id == "X11"].copy()
    x11["q"] = x11.q.astype(int)
    g = x11.groupby("q").mean_ba.agg(["mean", "min", "max"])
    ax.plot(g.index, g["mean"], "-o", ms=3.0, lw=1.2, color=BLUE)
    ax.fill_between(g.index, g["min"], g["max"], color=BLUE, alpha=0.15, lw=0)
    ax.axhline(0.5, color=GREY, ls=":", lw=0.9)
    ax.set_xlabel("qubits $q$")
    ax.set_ylabel("balanced accuracy")
    ax.set_ylim(0.56, 0.67)
    ax.set_xticks([2, 4, 6, 8, 10, 12])
    ax.set_title("(a) E9b accuracy vs $q$", fontsize=7.5, loc="left")


def panel_b(ax):
    d = pd.read_csv(R_ / "E10_postselect.csv")
    g = d.groupby("R").postselection_probability.agg(["mean", "std"])
    ax.errorbar(g.index, g["mean"], yerr=g["std"], fmt="-o", ms=3.0, lw=1.2,
                capsize=2, color=RED, label="measured")
    ax.plot(g.index, 1.0 / g.index, "--", lw=1.0, color=GREY, label="$1/R$ pixels")
    ax.set_xlabel("acceleration $R$")
    ax.set_ylabel("postselection success")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(list(g.index))
    ax.legend(frameon=False, fontsize=6.0, loc="lower left", handlelength=1.4)
    ax.set_title("(b) E10 postselection", fontsize=7.5, loc="left")


def panel_c(ax):
    c = pd.read_csv(R_ / "E11_cost.csv")
    rows = list(c.itertuples())
    names = [("$32^2$, $\\mu$=10$^{%d}$" % round(np.log10(r.mu))) if r.operator == "32x32"
             else "$128^2$" for r in rows]
    y = [r.hhl_over_cg for r in rows]
    pos = np.arange(len(rows))[::-1]
    ax.barh(pos, y, color=BLUE, height=0.6)
    ax.set_xscale("log")
    ax.set_yticks(pos)
    ax.set_yticklabels(names, fontsize=6.3)
    ax.set_xlabel("HHL depth / CG work")
    ax.set_xlim(1e2, 1e9)
    for p, r in zip(pos, rows):
        ax.text(r.hhl_over_cg * 1.3, p, f"$\\kappa$={r.kappa:.0f}", va="center", fontsize=5.8)
    ax.set_title("(c) E11 cost proxy", fontsize=7.5, loc="left")


def main():
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.85))
    panel_a(axes[0])
    panel_b(axes[1])
    panel_c(axes[2])
    fig.subplots_adjust(wspace=0.42, left=0.075, right=0.985, bottom=0.22, top=0.9)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig13_quantum.png", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "fig13_quantum.pdf", bbox_inches="tight", pad_inches=0.02)
    print("figure fig13_quantum")


if __name__ == "__main__":
    main()
