"""Extend Fig. 3 with an R = 8 row and one explicit failure case.

POST HOC / EXPLORATORY.  The original figure showed two successful examples at
R = 4, 25 dB.  This script rebuilds it with three cases:

  * a successful R = 4 reconstruction (slice 15),
  * the same kind of slice at R = 8 (slice 19),
  * an explicit failure case at R = 2, 25 dB where M2 has lower PSNR than M0
    (slice 117; identified from results/e1_metrics.csv).

It writes results/followup/fig03_cases.csv and results/figures/fig03_examples.png/pdf.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from src import common, metrics

CASES = [
    ("R=4 success", 15, 4),
    ("R=8 success", 19, 8),
    ("R=2 failure", 117, 2),
]


def main() -> None:
    df, img, msk, splits = common.load_all()
    hyper = common.load_hyper()
    snr = 25.0
    out = config.RESULTS_DIR / "followup"
    out.mkdir(parents=True, exist_ok=True)
    figdir = config.RESULTS_DIR / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    rows, panels = [], []
    for label, i, R in CASES:
        x, mask = img[i], msk[i]
        xhs = {}
        for m in common.METHODS:
            p = common.params_for(hyper, m, R, snr)
            xh, _ = common.reconstruct(x, i, m, R, snr, p, use_cache=True)
            xhs[m] = xh
            met = metrics.all_metrics(xh, x, mask)
            rows.append(dict(case=label, slice_index=i, R=R, snr=snr, method=m, **met))
        panels.append((label, x, mask, xhs))

    pd.DataFrame(rows).to_csv(out / "fig03_cases.csv", index=False)
    print(pd.DataFrame(rows)[["case", "R", "method", "psnr", "ssim", "roi_nmse"]].to_string(index=False))

    fig, axs = plt.subplots(2 * len(panels), 4, figsize=(8.2, 2.05 * 2 * len(panels)))
    for r, (label, x, mask, xhs) in enumerate(panels):
        for c, m in enumerate(common.METHODS, start=1):
            xh = xhs[m]
            axs[2 * r, c].imshow(xh, cmap="gray", vmin=0, vmax=1)
            met = metrics.all_metrics(xh, x, mask)
            axs[2 * r, c].set_title(f"{label}: {m}\n{met['psnr']:.2f} dB")
            err = axs[2 * r + 1, c].imshow(np.abs(xh - x), cmap="magma", vmin=0, vmax=0.3)
            axs[2 * r + 1, c].contour(mask, levels=[0.5], colors="c", linewidths=0.6)
            axs[2 * r + 1, c].set_title(f"|error|  ROI NMSE={met['roi_nmse']:.3f}", fontsize=7)
        axs[2 * r, 0].imshow(x, cmap="gray", vmin=0, vmax=1)
        axs[2 * r, 0].contour(mask, levels=[0.5], colors="y", linewidths=0.6)
        axs[2 * r, 0].set_title(f"truth + tumor mask\n{label}")
        axs[2 * r + 1, 0].axis("off")
    for ax in axs.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.tight_layout(h_pad=0.7)
    fig.savefig(figdir / "fig03_examples.png", dpi=300, bbox_inches="tight")
    fig.savefig(figdir / "fig03_examples.pdf", bbox_inches="tight")
    print("wrote", figdir / "fig03_examples.png")


if __name__ == "__main__":
    main()
