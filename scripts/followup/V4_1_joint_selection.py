"""V4.1 joint (lambda, mu, K) selection for M2* on validation only.

The rule is fixed in ``V4_1_DESIGN.md``, committed before this script ran.
The v3 files are read but never overwritten.  The v3.2/v4 operating point is
kept as a sensitivity row; the v4.1 point is the joint validation selection.

Stages
------
``grid``
    Run the full 7 lambda x 6 mu validation grid at 25 dB for R = 2..16, store
    the padded per-slice curves and the mean curve for every cell.
``eval``
    Evaluate the selected (lambda*, mu*, K*) on all 79 recon_eval slices.
``points``
    Build the old-vs-new operating-point table.
``inference``
    Patient-clustered inference for the v4.1 point and the v3 point.

Outputs are listed in ``V4_1_DESIGN.md``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import stats
from src.followup_stats import pad_curve, select_joint_cells, select_k
import scripts.followup.V3_recon as v3
from scripts.followup.V3_recon import HIGH_R, OUT, m2_eval_one, m2_val_iterates

RS = list(config.R_LIST) + HIGH_R
SNR = config.SNR_PRIMARY
LAMS = list(config.M2_LAMBDAS)
MUS = [1e-4, 1e-3, 1e-2, 1e-1, 10.0 ** -0.5, 1.0]
K_MAX = config.IRLS_OUTER_MAX
TIE_DB = 0.01
CELL_TIE = 1e-9


def run_grid(n_jobs: int) -> dict:
    df, splits = v3._load()
    val = list(splits["recon_val"]["slice_index"])
    pid_map = df.set_index("index")["pid"].astype(str).to_dict()

    curve_rows, grid_rows, selection_rows = [], [], []
    summary = {}
    for R in RS:
        print(f"V4.1 joint grid R={R} SNR={SNR}: {len(LAMS)}x{len(MUS)}x{len(val)} runs", flush=True)
        jobs = [(lam, mu, i) for lam in LAMS for mu in MUS for i in val]
        curves = Parallel(n_jobs=n_jobs)(
            delayed(m2_val_iterates)(i, v3.IMG[i], R, SNR, {"lam": lam, "mu": mu})
            for lam, mu, i in jobs
        )
        by_cell = {}
        for (lam, mu, i), curve in zip(jobs, curves):
            by_cell.setdefault((lam, mu), {})[int(i)] = np.asarray(curve, dtype=np.float64)

        for (lam, mu), per_slice in by_cell.items():
            mat = np.vstack([pad_curve(per_slice[i]) for i in val])
            mean = mat.mean(axis=0)
            kstar = select_k(mean)
            k = int(kstar)
            for j, i in enumerate(val):
                for kk in range(K_MAX + 1):
                    curve_rows.append(
                        dict(
                            slice_index=int(i),
                            pid=pid_map.get(int(i), "nan"),
                            R=int(R),
                            snr=25,
                            lam=float(lam),
                            mu=float(mu),
                            K=int(kk),
                            psnr=float(mat[j, kk]),
                        )
                    )
            for kk, v in enumerate(mean):
                grid_rows.append(dict(R=int(R), snr=25, lam=float(lam), mu=float(mu), K=int(kk), val_psnr=float(v)))
            row = dict(
                R=int(R),
                snr=25,
                lam=float(lam),
                mu=float(mu),
                K=k,
                val_psnr=float(mean[k]),
                lam_at_edge=bool(np.isclose(lam, min(LAMS)) or np.isclose(lam, max(LAMS))),
                mu_at_edge=bool(np.isclose(mu, min(MUS)) or np.isclose(mu, max(MUS))),
            )
            selection_rows.append(row)

    pd.DataFrame(curve_rows).to_csv(OUT / "V4_1_joint_curves.csv", index=False)
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(OUT / "V4_1_joint_grid.csv", index=False)
    sel = pd.DataFrame(selection_rows)

    best_rows = []
    for R in RS:
        sub = sel[sel.R == R].to_dict("records")
        best = select_joint_cells(sub, tie_db=CELL_TIE)
        for r in sub:
            r["selected"] = (
                np.isclose(r["lam"], best["lam"])
                and np.isclose(r["mu"], best["mu"])
                and int(r["K"]) == int(best["K"])
            )
            # Flag near-ties at the cell level for the audit trail.
            r["cell_gap_db"] = float(best["val_psnr"] - r["val_psnr"])
        best_rows.append(best)
        summary[f"R{R}"] = dict(
            lam=float(best["lam"]),
            mu=float(best["mu"]),
            K=int(best["K"]),
            val_psnr=float(best["val_psnr"]),
            lam_at_edge=bool(best["lam_at_edge"]),
            mu_at_edge=bool(best["mu_at_edge"]),
            n_slices=len(val),
            n_curves=int(mat.shape[0]),
        )
        print(summary[f"R{R}"], flush=True)

    sel = pd.DataFrame(selection_rows)
    sel["cell_gap_db"] = np.nan
    for R in RS:
        best = next(b for b in best_rows if b["R"] == R)
        idx = sel.index[sel.R == R]
        sel.loc[idx, "cell_gap_db"] = best["val_psnr"] - sel.loc[idx, "val_psnr"]
        sel.loc[idx, "selected"] = False
        hit = idx[
            np.isclose(sel.loc[idx, "lam"], best["lam"])
            & np.isclose(sel.loc[idx, "mu"], best["mu"])
            & (sel.loc[idx, "K"].astype(int) == int(best["K"]))
        ]
        sel.loc[hit, "selected"] = True
    sel.to_csv(OUT / "V4_1_selection.csv", index=False)

    doc = dict(
        status="post hoc; joint selection rule fixed in V4_1_DESIGN.md before the grid run",
        design="V4_1_DESIGN.md",
        design_commit="the commit that added V4_1_DESIGN.md",
        rule=(
            "padded mean over all 30 recon_val slices; K* = smallest K within 0.01 dB of the "
            "cell maximum; select (lambda, mu, K*) by highest padded validation mean; "
            "ties: smallest K, smallest mu, largest lambda"
        ),
        lam_grid=LAMS,
        mu_grid=MUS,
        K_max=K_MAX,
        tie_db=TIE_DB,
        cell_tie=CELL_TIE,
        summary=summary,
    )
    (OUT / "V4_1_summary.json").write_text(json.dumps(doc, indent=1))
    return doc


def evaluate(n_jobs: int) -> pd.DataFrame:
    doc = json.loads((OUT / "V4_1_summary.json").read_text())["summary"]
    _df, splits = v3._load()
    ev = list(splits["recon_eval"]["slice_index"])
    rows = []
    for R in RS:
        rec = doc[f"R{R}"]
        params = dict(lam=float(rec["lam"]), mu=float(rec["mu"]))
        K = int(rec["K"])
        print(f"V4.1 eval R={R} lam={params['lam']:.4g} mu={params['mu']:.4g} K={K} on {len(ev)} slices", flush=True)
        rows.extend(
            Parallel(n_jobs=n_jobs)(
                delayed(m2_eval_one)(i, v3.IMG[i], v3.MSK[i], R, SNR, params, K) for i in ev
            )
        )
    d = pd.DataFrame(rows)
    d["lam"] = d["R"].map({R: float(doc[f"R{R}"]["lam"]) for R in RS})
    d["mu"] = d["R"].map({R: float(doc[f"R{R}"]["mu"]) for R in RS})
    d["K"] = d["R"].map({R: int(doc[f"R{R}"]["K"]) for R in RS})
    d["point"] = "v4.1_joint"
    d.to_csv(OUT / "V4_1_m2star_eval.csv", index=False)
    print(d.groupby("R", as_index=False).agg(psnr=("psnr", "mean"), ssim=("ssim", "mean"), roi=("roi_nmse", "mean")).to_string(index=False))
    return d


def _mean_psnr(d: pd.DataFrame) -> float:
    return float(d.psnr.mean()) if len(d) else float("nan")


def operating_points() -> pd.DataFrame:
    """Compare v3, v4-corrected, v4.1-joint and the v2-grid K=3 stop."""
    grid = pd.read_csv(OUT / "V4_1_joint_grid.csv")
    sel_v3 = pd.read_csv(OUT / "V3_m2star_selection.csv")
    sel_v3 = sel_v3[(sel_v3.snr.astype(str).str.replace(r"\.0$", "", regex=True) == "25") & sel_v3.selected]
    old_eval = pd.read_csv(OUT / "V3_m2star.csv")
    old_eval = old_eval[old_eval.snr.astype(str).str.replace(r"\.0$", "", regex=True) == "25"]
    corr_eval = pd.read_csv(OUT / "V4_m2star_corrected.csv")
    corr_eval = corr_eval[corr_eval.snr.astype(str).str.replace(r"\.0$", "", regex=True) == "25"]
    joint_eval = pd.read_csv(OUT / "V4_1_m2star_eval.csv")
    d1c = pd.read_csv(OUT / "D1c_early_stopping.csv")
    d1c = d1c[(d1c.snr == 25) & (d1c.outer_cap == 3)]

    summary = json.loads((OUT / "V4_1_summary.json").read_text())["summary"]
    kcorr = json.loads((OUT / "V4_kstar_robustness.json").read_text())["summary"]
    rows = []
    for R in RS:
        v3row = sel_v3[sel_v3.R == R].iloc[0]
        v3K = int(v3row.K)
        old = old_eval[(old_eval.R == R) & (old_eval.outer_cap == v3K)]
        corrK = int(kcorr[f"R{R}"]["full_K"])
        corr = corr_eval[(corr_eval.R == R) & (corr_eval.outer_cap == corrK)]
        joint = joint_eval[joint_eval.R == R]

        def grid_val(lam, mu, K):
            q = grid[(grid.R == R) & np.isclose(grid.lam, lam) & np.isclose(grid.mu, mu) & (grid.K == K)]
            return float(q.val_psnr.iloc[0]) if len(q) else float("nan")

        # v3 selected (lam, mu) from the frozen v3 summary.
        v3params = json.loads((OUT / "V3_m2_tuning_summary.json").read_text())["params"][f"R{R}_SNR25"]
        rows.append(
            dict(
                R=R,
                point="v3_selected",
                lam=float(v3params["lam"]),
                mu=float(v3params["mu"]),
                K=v3K,
                val_psnr_padded=grid_val(float(v3params["lam"]), float(v3params["mu"]), v3K),
                val_psnr_v3_available=float(v3row.val_psnr_mean),
                eval_psnr=_mean_psnr(old),
                n_eval=len(old),
            )
        )
        rows.append(
            dict(
                R=R,
                point="v4_corrected_K",
                lam=float(v3params["lam"]),
                mu=float(v3params["mu"]),
                K=corrK,
                val_psnr_padded=float(kcorr[f"R{R}"]["full_psnr"]),
                val_psnr_v3_available=float(kcorr[f"R{R}"]["frozen_curve_psnr"]),
                eval_psnr=_mean_psnr(corr),
                n_eval=len(corr),
            )
        )
        rec = summary[f"R{R}"]
        rows.append(
            dict(
                R=R,
                point="v4.1_joint",
                lam=float(rec["lam"]),
                mu=float(rec["mu"]),
                K=int(rec["K"]),
                val_psnr_padded=float(rec["val_psnr"]),
                val_psnr_v3_available=float("nan"),
                eval_psnr=_mean_psnr(joint),
                n_eval=len(joint),
            )
        )
        # The v2-grid / D1c early stop, available for R <= 8.
        sub = d1c[d1c.R == R]
        if len(sub):
            v2lam = float(json.loads((OUT / "V3_m2_tuning_summary.json").read_text())["params"][f"R{R}_SNR25"]["lam"])
            rows.append(
                dict(
                    R=R,
                    point="v2_grid_mu1e-2_K3",
                    lam=v2lam,
                    mu=1e-2,
                    K=3,
                    val_psnr_padded=grid_val(v2lam, 1e-2, 3),
                    val_psnr_v3_available=float("nan"),
                    eval_psnr=_mean_psnr(sub),
                    n_eval=len(sub),
                )
            )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "V4_1_operating_points.csv", index=False)
    print(d.to_string(index=False))
    return d


def inference() -> pd.DataFrame:
    """Patient-clustered inference for the v3, v4 and v4.1 operating points."""
    import scripts.followup.V4_inference as v4i

    # v3 selected point, materialised once for the inference helper.
    sel = pd.read_csv(OUT / "V3_m2star_selection.csv")
    sel = sel[(sel.snr.astype(str).str.replace(r"\.0$", "", regex=True) == "25") & sel.selected]
    old = pd.read_csv(OUT / "V3_m2star.csv")
    old = old[old.snr.astype(str).str.replace(r"\.0$", "", regex=True) == "25"]
    v3frames = []
    for _, r in sel.iterrows():
        sub = old[(old.R == int(r.R)) & (old.outer_cap == int(r.K))].copy()
        v3frames.append(sub)
    v3eval = pd.concat(v3frames, ignore_index=True)
    v3eval.to_csv(OUT / "V4_1_m2star_v3_selected_eval.csv", index=False)

    specs = [
        ("v4.1_joint", OUT / "V4_1_m2star_eval.csv", "M2*_joint"),
        ("v4_corrected", OUT / "V4_m2star_corrected.csv", "M2*_v4"),
        ("v3_selected", OUT / "V4_1_m2star_v3_selected_eval.csv", "M2*_v3"),
    ]
    frames = []
    for name, path, label in specs:
        d = v4i.build_slice_table(path, label)
        long = d.melt(
            id_vars=["slice_index", "pid", "method", "R"],
            value_vars=v4i.METRICS,
            var_name="metric",
            value_name="value",
        )
        inf = v4i.analyse(long, a_label=label)
        inf["operating_point"] = name
        frames.append(inf)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT / "V4_1_inference.csv", index=False)
    doc = dict(
        status="post hoc; exploratory",
        design="V4_1_DESIGN.md and V4_DESIGN.md",
        unit="patient mean over recon_eval slices; 40 patients, 79 slices",
        claim_rule="Holm p < 0.05 and the paired bootstrap 95% CI excludes zero",
        points=[s[0] for s in specs],
        results=out.to_dict("records"),
    )
    (OUT / "V4_1_inference.json").write_text(json.dumps(doc, indent=1))
    show = out[out.metric.isin(["psnr", "roi_nmse"])].copy()
    print(
        show[["operating_point", "R", "metric", "B", "mean_diff", "ci_lo", "ci_hi", "p_holm", "significant"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4g}")
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["grid", "eval", "points", "inference", "all"], default="all")
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage in ("grid", "all"):
        run_grid(a.n_jobs)
    if a.stage in ("eval", "all"):
        evaluate(a.n_jobs)
    if a.stage in ("points", "all"):
        operating_points()
    if a.stage in ("inference", "all"):
        inference()


if __name__ == "__main__":
    main()
