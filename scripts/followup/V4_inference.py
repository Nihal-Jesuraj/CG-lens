"""V4 patient-clustered inference for the v3 reconstruction comparisons.

POST HOC (v4).  The v3 comparison table is slice-level; this script answers the
referee question "is the difference distinguishable from zero once slices are
clustered by patient?".  It adds no new data and no new reconstruction.

For each 25 dB cell and metric it forms, for every patient, the mean over that
patient's `recon_eval` slices, then the paired difference M2* - comparator.
The 95 % interval is a percentile bootstrap over patients (B = 10 000); the
p-value is a two-sided Wilcoxon signed-rank test on the patient-level paired
differences; Holm is applied within each (R, metric) family of five
comparisons.  A difference is called significant only if the Holm p < 0.05 and
the interval excludes zero, matching the v2 E1 claim rule.

Outputs
-------
``results/followup/V4_recon_inference.csv``
``results/followup/V4_recon_inference.json``
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import stats

OUT = config.RESULTS_DIR / "followup"
METRICS = ["psnr", "roi_nmse", "ssim"]
COMPARATORS = ["M0", "M1", "ADMM", "PDHG", "wavelet"]
HIGH_R = [12, 16]


def _snr(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["snr"] = d["snr"].astype(str).str.replace(r"\.0$", "", regex=True)
    return d


def build_slice_table(m2star_path: Path | None = None, m2star_label: str = "M2*") -> pd.DataFrame:
    """One row per (slice, R, method) at 25 dB, with patient id."""
    frames = []

    e1 = pd.read_csv(config.RESULTS_DIR / "e1_metrics.csv")
    e1 = _snr(e1)
    e1 = e1[(e1.snr == "25") & (e1.method.isin(["M0", "M1"]))]
    e1 = e1[["slice_index", "pid", "method", "R", "psnr", "ssim", "roi_nmse"]]
    frames.append(e1)

    # M2*: default is the corrected padded-mean selection.  A caller can pass a
    # different evaluation file (e.g. the v3 or v4.1 point) and label.
    pid = pd.read_csv(config.RESULTS_DIR / "e1_metrics.csv")[["slice_index", "pid"]].drop_duplicates()
    if m2star_path is not None:
        m2s = _snr(pd.read_csv(m2star_path))
        m2s = m2s[m2s.snr == "25"].copy()
        m2s["method"] = m2star_label
        m2s = m2s.merge(pid, on="slice_index", how="left")
    else:
        corrected = OUT / "V4_m2star_corrected.csv"
        if corrected.exists():
            m2s = _snr(pd.read_csv(corrected))
            m2s = m2s[m2s.snr == "25"].copy()
            m2s["method"] = m2star_label
            m2s = m2s.merge(pid, on="slice_index", how="left")
        else:
            sel = _snr(pd.read_csv(OUT / "V3_m2star_selection.csv"))
            m2 = _snr(pd.read_csv(OUT / "V3_m2star.csv"))
            rows = []
            for _, r in sel[sel.selected].iterrows():
                R, snr, K = int(r.R), str(r.snr), int(r.K)
                if snr != "25":
                    continue
                sub = m2[(m2.R == R) & (m2.snr == snr) & (m2.outer_cap == K)].copy()
                sub["method"] = m2star_label
                rows.append(sub)
            m2s = pd.concat(rows, ignore_index=True).merge(pid, on="slice_index", how="left")
    frames.append(m2s[["slice_index", "pid", "method", "R", "psnr", "ssim", "roi_nmse"]])

    wav = _snr(pd.read_csv(OUT / "V3_wavelet.csv"))
    wav = wav[wav.snr == "25"].copy()
    wav["method"] = "wavelet"
    wav = wav.merge(pid, on="slice_index", how="left")
    frames.append(wav[["slice_index", "pid", "method", "R", "psnr", "ssim", "roi_nmse"]])

    mat = _snr(pd.read_csv(OUT / "V3_matched_solvers.csv"))
    mat = mat[mat.snr == "25"].copy()
    mat["method"] = mat["solver"]
    mat = mat.merge(pid, on="slice_index", how="left")
    frames.append(mat[["slice_index", "pid", "method", "R", "psnr", "ssim", "roi_nmse"]])

    hi = _snr(pd.read_csv(OUT / "V3_highR_recon.csv"))
    hi = hi[hi.snr == "25"].copy()
    hi = hi.merge(pid, on="slice_index", how="left")
    frames.append(hi[["slice_index", "pid", "method", "R", "psnr", "ssim", "roi_nmse"]])

    # High-R matched solvers, when the D2 stage has produced them.
    hmat_path = OUT / "V3_matched_highR_solvers.csv"
    if hmat_path.exists():
        hmat = _snr(pd.read_csv(hmat_path))
        hmat = hmat[hmat.snr == "25"].copy()
        hmat["method"] = hmat["solver"]
        hmat = hmat.merge(pid, on="slice_index", how="left")
        frames.append(hmat[["slice_index", "pid", "method", "R", "psnr", "ssim", "roi_nmse"]])

    d = pd.concat(frames, ignore_index=True)
    d = d.dropna(subset=["pid"])
    d["pid"] = d["pid"].astype(str)
    return d


def _wilcoxon(d: np.ndarray) -> float:
    if np.allclose(d, 0.0):
        return 1.0
    return float(sps.wilcoxon(d, zero_method="wilcox").pvalue)


def analyse(d: pd.DataFrame, a_label: str = "M2*") -> pd.DataFrame:
    rows = []
    for (R, metric), g in d.groupby(["R", "metric"]):
        piv = g.pivot_table(index="pid", columns="method", values="value", aggfunc="mean")
        if a_label not in piv:
            continue
        for comp in COMPARATORS:
            if comp not in piv:
                continue
            pair = piv[[a_label, comp]].dropna()
            diff = (pair[a_label] - pair[comp]).to_numpy()
            ci = stats.mean_diff_ci(diff, seed_keys=(41, int(R), METRICS.index(metric), COMPARATORS.index(comp)))
            rows.append(
                dict(
                    R=int(R),
                    snr="25",
                    metric=metric,
                    A=a_label,
                    B=comp,
                    n_patients=len(diff),
                    mean_diff=float(np.mean(diff)),
                    ci_lo=float(ci["lo"]),
                    ci_hi=float(ci["hi"]),
                    wilcoxon_p=_wilcoxon(diff),
                    median_diff=float(np.median(diff)),
                )
            )
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    out["significant"] = False
    for _, idx in out.groupby(["R", "metric"]).groups.items():
        out.loc[idx, "p_holm"] = stats.holm(out.loc[idx, "wilcoxon_p"].to_numpy())
    out["significant"] = (out.p_holm < config.ALPHA) & ((out.ci_lo > 0) | (out.ci_hi < 0))
    out["ci_excludes_zero"] = (out.ci_lo > 0) | (out.ci_hi < 0)
    return out


def main() -> None:
    d = build_slice_table()
    long = d.melt(id_vars=["slice_index", "pid", "method", "R"], value_vars=METRICS, var_name="metric", value_name="value")
    inf = analyse(long)
    inf.to_csv(OUT / "V4_recon_inference.csv", index=False)

    doc = dict(
        status="post hoc (v4); exploratory, not part of the v2 pre-declared family",
        design="V4_DESIGN.md",
        unit="patient mean over recon_eval slices; 40 patients, 79 slices",
        bootstrap_B=config.BOOT_B,
        alpha=config.ALPHA,
        claim_rule="Holm p < 0.05 and the paired bootstrap 95% CI excludes zero",
        m2star_rule=("padded-mean K* (V4 corrected)" if (OUT / "V4_m2star_corrected.csv").exists() else "available-case K* (v3)"),
        families={f"R{R}_{m}": COMPARATORS for R in sorted(long.R.unique()) for m in METRICS},
        results=inf.to_dict("records"),
    )
    (OUT / "V4_recon_inference.json").write_text(json.dumps(doc, indent=1))

    show = inf[inf.metric.isin(["psnr", "roi_nmse"])].copy()
    show["ci"] = show.apply(lambda r: f"[{r.ci_lo:+.3g}, {r.ci_hi:+.3g}]", axis=1)
    print(
        show[["R", "metric", "B", "n_patients", "mean_diff", "ci", "wilcoxon_p", "p_holm", "significant"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4g}")
    )


if __name__ == "__main__":
    main()
