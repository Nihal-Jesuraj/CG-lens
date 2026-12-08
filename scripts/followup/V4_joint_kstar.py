"""V4 caveat closure: joint lambda-mu grid (D3) and K* robustness (D4).

POST HOC / EXPLORATORY (v4).  Both analyses use ``recon_val`` only; no
``recon_eval`` slice enters the selection.  The frozen M2* operating point is
not changed.  The point is to say honestly whether the sequential tuning was
jointly optimal and whether the selected stop survives patient resampling.

Outputs
-------
``V3_joint_tuning.csv``, ``V3_joint_summary.json``
``V3_m2star_val_curves.csv``, ``V4_kstar_robustness.json``
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from experiments.tune import tune_cell
import scripts.followup.V3_recon as v3
from scripts.followup.V3_recon import HIGH_R, OUT, load_v3_params, m2_val_iterates, select_k

MUS_JOINT = [1e-4, 1e-3, 1e-2, 1e-1, 10.0 ** -0.5, 1.0]
BOOT_B = 2000


def joint_grid(n_jobs: int) -> dict:
    df, splits = v3._load()
    val = list(splits["recon_val"]["slice_index"])
    snr = config.SNR_PRIMARY
    rows, summary = [], []
    for R in (2, 4):
        print(f"V4 joint lambda-mu R={R} SNR={snr} on {len(val)} val slices", flush=True)
        best, cell = tune_cell("M2", R, snr, val, v3.IMG, config.M2_LAMBDAS, MUS_JOINT, n_jobs)
        rows.extend(cell)
        # The sequential choice recorded in the v3 freeze.
        seq = json.loads((OUT / "V3_m2_tuning_summary.json").read_text())["params"][f"R{R}_SNR25"]
        cell_df = pd.DataFrame(cell)
        seq_row = cell_df[(np.isclose(cell_df.lam, float(seq["lam"]))) & (np.isclose(cell_df.mu, float(seq["mu"])))]
        seq_psnr = float(seq_row.psnr_mean.iloc[0]) if len(seq_row) else float("nan")
        summary.append(
            dict(
                R=R,
                snr=25,
                frozen_regret=float(full[k_full] - full[frozen_k]),
            n_slices=len(val),
                sequential_lam=float(seq["lam"]),
                sequential_mu=float(seq["mu"]),
                sequential_psnr=seq_psnr,
                joint_lam=float(best["lam"]),
                joint_mu=float(best["mu"]),
                joint_psnr=float(best["psnr_mean"]),
                joint_minus_sequential=float(best["psnr_mean"] - seq_psnr),
                mu_at_edge=bool(best["mu"] in (min(MUS_JOINT), max(MUS_JOINT))),
                lam_at_edge=bool(best["still_at_edge"]),
                n_cells=len(cell),
            )
        )
        print(summary[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "V3_joint_tuning.csv", index=False)
    common_doc = dict(
        status="exploratory (v4 design committed before run)",
        design="V4_DESIGN.md",
        rule="joint grid over the frozen lambda grid (edge rule on lambda) and six mu values",
        mu_grid=MUS_JOINT,
        summary=summary,
    )
    (OUT / "V3_joint_summary.json").write_text(json.dumps(common_doc, indent=1))
    return common_doc


def _pad(curve: np.ndarray, length: int) -> np.ndarray:
    out = np.full(length, np.nan)
    out[: len(curve)] = curve
    if len(curve) < length:
        out[len(curve) :] = curve[-1]
    return out


def kstar_robustness(n_jobs: int) -> dict:
    df, splits = v3._load()
    val = list(splits["recon_val"]["slice_index"])
    pid = df.set_index("index").loc[val, "pid"].astype(str).to_numpy()
    params = load_v3_params()
    snr = config.SNR_PRIMARY
    rows, out = [], {}
    rng = np.random.default_rng(config.GLOBAL_SEED + 404)
    for R in list(config.R_LIST) + HIGH_R:
        print(f"V4 K* validation curves R={R} SNR={snr}", flush=True)
        curves = Parallel(n_jobs=n_jobs)(
            delayed(m2_val_iterates)(i, v3.IMG[i], R, snr, params[(R, snr)]) for i in val
        )
        L = max(len(c) for c in curves)
        M = np.vstack([_pad(np.asarray(c, float), L) for c in curves])
        for j, i in enumerate(val):
            for k, v in enumerate(M[j]):
                rows.append(dict(slice_index=int(i), pid=str(pid[j]), R=int(R), snr=25, K=int(k), psnr=float(v)))

        full = M.mean(axis=0)
        k_full = select_k(full)
        uniq = np.unique(pid)
        members = [np.flatnonzero(pid == u) for u in uniq]

        boot_k, boot_regret = [], []
        for _ in range(BOOT_B):
            pick = rng.integers(0, len(uniq), len(uniq))
            mean = np.vstack([M[members[b]] for b in pick]).mean(axis=0)
            kb = select_k(mean)
            boot_k.append(kb)
            boot_regret.append(float(full[k_full] - full[kb]))

        lopo_k, lopo_regret = [], []
        for b in range(len(uniq)):
            keep = np.concatenate([members[j] for j in range(len(uniq)) if j != b])
            mean = M[keep].mean(axis=0)
            kl = select_k(mean)
            lopo_k.append(kl)
            lopo_regret.append(float(full[k_full] - full[kl]))

        frozen_k = int(pd.read_csv(OUT / "V3_m2star_selection.csv").query("R == @R and snr == 25 and selected").K.iloc[0])
        # The v3 selection averaged each K over the slices that happened to run
        # that far, so late K values were estimated on a shrinking subset.  The
        # padded mean above is the defensible curve: a slice that converged
        # early keeps its converged value when the cap is raised.
        out[f"R{R}"] = dict(
            full_K=int(k_full),
            full_psnr=float(full[k_full]),
            frozen_K=frozen_k,
            frozen_curve_psnr=float(full[frozen_k]),
            corrected_minus_frozen_psnr=float(full[k_full] - full[frozen_k]),
            selection_rule="available-case mean (v3) vs padded mean (v4)",
            boot_B=BOOT_B,
            boot_K_mode=int(pd.Series(boot_k).mode().iloc[0]),
            boot_K_mean=float(np.mean(boot_k)),
            boot_K_p025=float(np.percentile(boot_k, 2.5)),
            boot_K_p975=float(np.percentile(boot_k, 97.5)),
            boot_share_frozen=float(np.mean(np.asarray(boot_k) == frozen_k)),
            boot_share_corrected=float(np.mean(np.asarray(boot_k) == k_full)),
            boot_regret_mean=float(np.mean(boot_regret)),
            boot_regret_max=float(np.max(boot_regret)),
            lopo_K_mode=int(pd.Series(lopo_k).mode().iloc[0]),
            lopo_K_min=int(np.min(lopo_k)),
            lopo_K_max=int(np.max(lopo_k)),
            lopo_share_frozen=float(np.mean(np.asarray(lopo_k) == frozen_k)),
            lopo_share_corrected=float(np.mean(np.asarray(lopo_k) == k_full)),
            lopo_regret_mean=float(np.mean(lopo_regret)),
            lopo_regret_max=float(np.max(lopo_regret)),
            frozen_regret=float(full[k_full] - full[frozen_k]),
            n_slices=len(val),
            n_patients=int(len(uniq)),
            curve=dict(K=list(range(L)), val_psnr=[float(x) for x in full]),
        )
        print(out[f"R{R}"], flush=True)

    pd.DataFrame(rows).to_csv(OUT / "V3_m2star_val_curves.csv", index=False)
    doc = dict(
        status="exploratory (v4 design committed before run)",
        design="V4_DESIGN.md",
        rule="recompute K* on patient bootstrap / leave-one-patient-out means; frozen K* unchanged",
        seed=config.GLOBAL_SEED + 404,
        summary=out,
    )
    (OUT / "V4_kstar_robustness.json").write_text(json.dumps(doc, indent=1))
    return doc


def corrected_m2star_eval(n_jobs: int) -> pd.DataFrame:
    """Evaluate the corrected K* on ``recon_eval`` and freeze a new CSV.

    The v3 ``V3_m2star.csv`` already contains most caps; only caps that the
    v3 selection never evaluated are run here.  Nothing in the v3 files is
    overwritten.
    """
    from scripts.followup.V3_recon import m2_eval_one

    doc = json.loads((OUT / "V4_kstar_robustness.json").read_text())["summary"]
    df, splits = v3._load()
    ev = list(splits["recon_eval"]["slice_index"])
    params = load_v3_params()
    old = pd.read_csv(OUT / "V3_m2star.csv")
    frames = []
    for R in list(config.R_LIST) + HIGH_R:
        rec = doc[f"R{R}"]
        K = int(rec["full_K"])
        have = old[(old.R == R) & (old.snr.astype(str) == "25") & (old.outer_cap == K)]
        if len(have) == len(ev):
            frames.append(have.copy())
            print(f"V4 corrected M2* R={R} K={K}: reuse {len(have)} slices", flush=True)
            continue
        print(f"V4 corrected M2* R={R} K={K}: evaluating {len(ev)} slices", flush=True)
        frames.append(
            pd.DataFrame(
                Parallel(n_jobs=n_jobs)(
                    delayed(m2_eval_one)(i, v3.IMG[i], v3.MSK[i], R, 25.0, params[(R, 25.0)], K) for i in ev
                )
            )
        )
    d = pd.concat(frames, ignore_index=True)
    d["K"] = d.apply(lambda r: int(doc[f"R{int(r.R)}"]["full_K"]), axis=1)
    d.to_csv(OUT / "V4_m2star_corrected.csv", index=False)
    print(d.groupby(["R", "outer_cap"], as_index=False).psnr.mean().to_string(index=False))
    return d


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["joint", "kstar", "corrected", "all"], default="all")
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage in ("joint", "all"):
        joint_grid(a.n_jobs)
    if a.stage in ("kstar", "all"):
        kstar_robustness(a.n_jobs)
    if a.stage in ("corrected", "all"):
        corrected_m2star_eval(a.n_jobs)


if __name__ == "__main__":
    main()
