"""Small, data-free helpers for the v4.1 analyses.

These functions are deliberately independent of the dataset and of the
reconstruction code so that the selection rules, bootstrap and aggregation can
be unit-tested on synthetic arrays.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def pad_curve(curve, length: int = 31) -> np.ndarray:
    """Pad a PSNR curve by carrying the last computed value forward."""
    c = np.asarray(curve, dtype=np.float64).ravel()
    if c.size == 0:
        raise ValueError("empty curve")
    out = np.full(int(length), np.nan, dtype=np.float64)
    n = min(c.size, int(length))
    out[:n] = c[:n]
    if n < int(length):
        out[n:] = c[n - 1]
    return out


def padded_mean_curve(curves, length: int | None = None) -> np.ndarray:
    """Mean of padded per-slice curves.  The length defaults to the longest curve."""
    curves = [np.asarray(c, dtype=np.float64).ravel() for c in curves]
    if not curves:
        raise ValueError("no curves")
    L = max(len(c) for c in curves) if length is None else int(length)
    return np.vstack([pad_curve(c, L) for c in curves]).mean(axis=0)


def select_k(curve, tol: float = 0.01) -> int:
    """Index of the maximum; ties within ``tol`` go to the smaller index."""
    c = np.asarray(curve, dtype=np.float64)
    if c.size == 0 or not np.isfinite(c).any():
        raise ValueError("empty or non-finite curve")
    best = float(np.nanmax(c))
    candidates = np.flatnonzero(c >= best - float(tol))
    return int(candidates[0])


def select_joint_cells(cells, tie_db: float = 1e-9) -> dict:
    """Select the best (lambda, mu, K) cell.

    ``cells`` is a sequence of dicts with ``lam``, ``mu``, ``K`` and
    ``val_psnr``.  The primary key is the validation PSNR; ties are broken by
    the smallest K, then the smallest mu, then the largest lambda.
    """
    rows = list(cells)
    if not rows:
        raise ValueError("no cells")

    def key(r):
        return (-float(r["val_psnr"]), int(r["K"]), float(r["mu"]), -float(r["lam"]))

    best = sorted(rows, key=key)[0]
    # Do not silently break a tie that is larger than the declared epsilon.
    close = [r for r in rows if float(r["val_psnr"]) >= float(best["val_psnr"]) - float(tie_db)]
    return sorted(close, key=key)[0]


def bootstrap_kstar(matrix, groups, B: int = 2000, seed: int = 0, tol: float = 0.01) -> dict:
    """Patient bootstrap of K* for a slice x K PSNR matrix."""
    M = np.asarray(matrix, dtype=np.float64)
    groups = np.asarray(groups).astype(str)
    if M.ndim != 2 or M.shape[0] != groups.size:
        raise ValueError("matrix must be slices x K and match groups")
    full = M.mean(axis=0)
    k_full = select_k(full, tol)
    uniq = np.unique(groups)
    members = [np.flatnonzero(groups == u) for u in uniq]
    rng = np.random.default_rng(seed)
    boot_k, boot_regret = [], []
    for _ in range(int(B)):
        pick = rng.integers(0, len(uniq), len(uniq))
        mean = np.vstack([M[members[b]] for b in pick]).mean(axis=0)
        kb = select_k(mean, tol)
        boot_k.append(kb)
        boot_regret.append(float(full[k_full] - full[kb]))
    boot_k = np.asarray(boot_k, dtype=int)
    return dict(
        n_patients=int(len(uniq)),
        full_K=int(k_full),
        full_psnr=float(full[k_full]),
        boot_K=boot_k,
        boot_regret=np.asarray(boot_regret, dtype=float),
        boot_K_mode=int(pd.Series(boot_k).mode().iloc[0]),
        boot_K_p025=float(np.percentile(boot_k, 2.5)),
        boot_K_p975=float(np.percentile(boot_k, 97.5)),
        boot_share_full=float(np.mean(boot_k == k_full)),
    )


def lopo_kstar(matrix, groups, tol: float = 0.01) -> list:
    """Leave-one-patient-out K* for a slice x K PSNR matrix."""
    M = np.asarray(matrix, dtype=np.float64)
    groups = np.asarray(groups).astype(str)
    if M.ndim != 2 or M.shape[0] != groups.size:
        raise ValueError("matrix must be slices x K and match groups")
    full = M.mean(axis=0)
    k_full = select_k(full, tol)
    uniq = np.unique(groups)
    members = [np.flatnonzero(groups == u) for u in uniq]
    out = []
    for j, u in enumerate(uniq):
        keep = np.concatenate([members[b] for b in range(len(uniq)) if b != j])
        kl = select_k(M[keep].mean(axis=0), tol)
        out.append(dict(held_out=str(u), K=int(kl), regret=float(full[k_full] - full[kl])))
    return out


def aggregate_quantum_runs(df) -> list:
    """Aggregate the 15-fold quantum diagnostics by level."""
    need = {
        "level",
        "fold",
        "repeat",
        "quantum_stable_rank",
        "rbf_stable_rank",
        "quantum_kta",
        "rbf_kta",
        "geometric_difference",
    }
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    agg = (
        df.groupby("level", as_index=False)
        .agg(
            n=("fold", "count"),
            n_folds=("fold", "nunique"),
            n_repeats=("repeat", "nunique"),
            quantum_stable_rank_mean=("quantum_stable_rank", "mean"),
            quantum_stable_rank_sd=("quantum_stable_rank", "std"),
            rbf_stable_rank_mean=("rbf_stable_rank", "mean"),
            rbf_stable_rank_sd=("rbf_stable_rank", "std"),
            quantum_kta_mean=("quantum_kta", "mean"),
            quantum_kta_sd=("quantum_kta", "std"),
            rbf_kta_mean=("rbf_kta", "mean"),
            rbf_kta_sd=("rbf_kta", "std"),
            geometric_difference_mean=("geometric_difference", "mean"),
            geometric_difference_sd=("geometric_difference", "std"),
        )
    )
    return agg.to_dict("records")


def select_interior_lambda(frame, group_cols, lam_col: str = "lam", value_col: str = "psnr") -> list:
    """Select the best lambda per group and flag an interior optimum."""
    rows = []
    for keys, g in frame.groupby(list(group_cols), sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        by_lam = g.groupby(lam_col)[value_col].mean().sort_index()
        if by_lam.empty:
            continue
        best_lam = float(by_lam.idxmax())
        lams = by_lam.index.to_numpy(dtype=float)
        at_edge = bool(np.isclose(best_lam, lams.min()) or np.isclose(best_lam, lams.max()))
        pos = int(np.flatnonzero(np.isclose(lams, best_lam))[0])
        neighbours = []
        if pos > 0:
            neighbours.append(float(by_lam.iloc[pos] - by_lam.iloc[pos - 1]))
        if pos < len(by_lam) - 1:
            neighbours.append(float(by_lam.iloc[pos] - by_lam.iloc[pos + 1]))
        row = {k: v for k, v in zip(group_cols, keys)}
        row.update(
            lam=best_lam,
            value=float(by_lam.loc[best_lam]),
            at_edge=at_edge,
            min_neighbour_gap_db=float(min(neighbours)) if neighbours else float("nan"),
            n_lams=int(len(by_lam)),
        )
        rows.append(row)
    return rows
