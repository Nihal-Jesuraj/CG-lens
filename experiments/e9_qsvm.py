"""E9: quantum-kernel SVM versus an RBF control on identical q=8 PCA features.

Everything here is an exact classical statevector simulation (NumPy
``complex128``); no quantum speedup or hardware result is claimed.

The pre-registration is ``results/E9_prereg.json``, committed and tagged
``e9-prereg``.  The runner refuses to start unless every pinned code SHA-256,
every data SHA-256, and the tagged pre-registration itself match.  Amendment 1
(``results/E9_prereg_amendment_1.json``, tagged ``e9-prereg-amendment-1``) is
verified in the same way and supplies the amended ``s`` grid.

Modes
-----
``--smoke``
    One outer fold, non-primary cells only: X5 (R=8, 25 dB) on ``original`` and
    ``M0``, and X6 (R=4, SNR=inf) on ``M1`` and ``M2``.  Writes
    ``results/E9_smoke*.{json,csv}``.  It never touches R=4 / 25 dB.
``--primary``
    The 15-fold primary family: QSVM - RBF(q=8) at the four declared levels,
    Holm over four two-sided Nadeau--Bengio tests, patient-clustered bootstrap
    CIs, and both MDE levels.
``--exploratory``
    X1--X8 and X11, after ``--primary`` (it reads the primary tuning and
    diagnostics).  Descriptive patient-clustered CIs only; no p-values.
``--all``
    Primary followed by exploratory in one process.

Outputs (declared in the pre-registration)
------------------------------------------
``results/E9_primary.json``
``results/E9_folds.csv``
``results/E9_tuning.json``
``results/E9_diagnostics.json``
``results/E9_exploratory.csv``
plus ``results/E9_oof.csv`` for audit of the bootstrap inputs.

Edge-rule interpretation
------------------------
The pre-registration says "append one value beyond that edge" but also quotes a
worst case of 6x6 = 36 configs, which would require two appended values per
parameter.  Amendment 1 (A2) resolves this in favour of the literal one-value
step: a 4x4 base grid becomes at most 5x5 = 25 configs, with at most one
extension per parameter and at most two per fold.  Amendment 1 (A1) also moves
the ``s`` grid from ``[0.25, 0.5, 1, 2]`` to ``[0.0125, 0.025, 0.05, 0.1]``,
because the declared grid put every smoke-cell optimum at the lower edge with a
near-diagonal kernel.  Both changes are recorded in the outputs.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

import config
from src import common, pca as pcam, stats, svm
from src.quantum import feature_maps as fm, kernels as kn

PREREG_PATH = config.RESULTS_DIR / "E9_prereg.json"
AMENDMENT_PATH = config.RESULTS_DIR / "E9_prereg_amendment_1.json"
PRIMARY_R, PRIMARY_SNR = config.R_PRIMARY, config.SNR_PRIMARY
PRIMARY_LEVELS = ["original"] + [common.cond_name(m, PRIMARY_R, PRIMARY_SNR) for m in common.METHODS]
C_GRID = list(config.C_GRID)
S_GRID = [0.25, 0.5, 1.0, 2.0]  # declared grid; amendment 1 (A1) overrides it after verification
G_GRID = [0.01, 0.1, 1.0, 10.0]
SHOT_S = [1000, 10000]
SHOT_DRAWS = 5
X8_RUN_ID = 8
X11_QS = list(range(2, 13))

EDGE_NOTE = (
    "The pre-registration's 'one value beyond that edge' step and its "
    "'6x6 = 36' worst case are inconsistent: one value gives 5x5 = 25. "
    "Amendment 1 (A2) resolves this in favour of the literal one-value step, "
    "with at most one extension per parameter and at most two per fold."
)

_FEATURE_CACHE: dict[str, np.ndarray] = {}


# --------------------------------------------------------------------------- hashes
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _git_blob(rev_path: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(config.ROOT), "show", rev_path])


def verify_prereg() -> dict:
    """Refuse to run on any mismatch; return the parsed pre-registration."""
    if not PREREG_PATH.exists():
        raise SystemExit(f"missing pre-registration: {PREREG_PATH}")
    prereg = json.loads(PREREG_PATH.read_text())
    errors: list[str] = []

    print("verifying pinned code SHA-256 ...", flush=True)
    for rel, expected in prereg["code"]["sha256"].items():
        path = config.ROOT / rel
        actual = sha256_file(path)
        if actual != expected:
            errors.append(f"working tree {rel}: {actual} != {expected}")
        try:
            committed = hashlib.sha256(_git_blob(f"HEAD:{rel}")).hexdigest()
        except subprocess.CalledProcessError as exc:
            errors.append(f"cannot read HEAD:{rel}: {exc}")
        else:
            if committed != expected:
                errors.append(f"HEAD:{rel}: {committed} != {expected}")
        print(f"  {'OK' if actual == expected else 'MISMATCH'} {rel} {actual}", flush=True)

    print("verifying data SHA-256 ...", flush=True)
    for rel, expected in prereg["data"]["sha256"].items():
        path = config.ROOT / rel
        actual = sha256_file(path)
        if actual != expected:
            errors.append(f"data {rel}: {actual} != {expected}")
        print(f"  {'OK' if actual == expected else 'MISMATCH'} {rel} {actual}", flush=True)

    print("verifying the tagged pre-registration ...", flush=True)
    try:
        tagged = hashlib.sha256(_git_blob("e9-prereg:results/E9_prereg.json")).hexdigest()
    except subprocess.CalledProcessError as exc:
        errors.append(f"cannot read e9-prereg:results/E9_prereg.json: {exc}")
    else:
        actual = sha256_file(PREREG_PATH)
        if tagged != actual:
            errors.append(f"results/E9_prereg.json: {actual} != tagged {tagged}")
        print(f"  {'OK' if tagged == actual else 'MISMATCH'} e9-prereg {actual}", flush=True)

    if errors:
        raise SystemExit("E9 pre-registration verification failed:\n  " + "\n  ".join(errors))
    return prereg


def verify_amendment(prereg: dict) -> tuple[dict, str]:
    """Verify amendment 1 against the pre-registration and its tag."""
    if not AMENDMENT_PATH.exists():
        raise SystemExit(f"missing pre-registration amendment: {AMENDMENT_PATH}")
    amendment = json.loads(AMENDMENT_PATH.read_text())
    actual = sha256_file(AMENDMENT_PATH)
    errors: list[str] = []
    print("verifying amendment 1 ...", flush=True)
    if amendment.get("prereg_sha256") != sha256_file(PREREG_PATH):
        errors.append("amendment prereg_sha256 does not match results/E9_prereg.json")
    if amendment.get("prereg_git_head") != prereg["code"]["git_head"]:
        errors.append("amendment prereg_git_head does not match the pre-registration")
    try:
        tagged = hashlib.sha256(
            _git_blob("e9-prereg-amendment-1:results/E9_prereg_amendment_1.json")).hexdigest()
    except subprocess.CalledProcessError as exc:
        errors.append(f"cannot read e9-prereg-amendment-1:results/E9_prereg_amendment_1.json: {exc}")
    else:
        if tagged != actual:
            errors.append(f"results/E9_prereg_amendment_1.json: {actual} != tagged {tagged}")
        print(f"  {'OK' if tagged == actual else 'MISMATCH'} e9-prereg-amendment-1 {actual}", flush=True)
    if errors:
        raise SystemExit("E9 amendment verification failed:\n  " + "\n  ".join(errors))
    return amendment, actual


def amended_s_grid(amendment: dict) -> list[float]:
    """The s grid declared by amendment 1 (A1)."""
    for change in amendment.get("changes", []):
        if change.get("id") == "A1":
            grid = [float(v) for v in change["to"]]
            if len(grid) != 4 or sorted(grid) != grid or len(set(grid)) != 4:
                raise SystemExit(f"amendment 1 A1 grid is not four increasing distinct values: {grid}")
            return grid
    raise SystemExit("amendment 1 has no A1 (s grid) change")


# --------------------------------------------------------------------------- data
def level_spec(level: str) -> tuple[str, int | None, float | None]:
    """'M1_R4_SNR25' -> ('M1', 4, 25.0); 'original' -> ('original', None, None)."""
    if level == "original":
        return "original", None, None
    method, rest = level.split("_", 1)
    rpart, spart = rest.split("_", 1)
    R = int(rpart[1:])
    snr_s = spart[3:]
    snr = math.inf if snr_s == "inf" else float(snr_s)
    return method, R, snr


def load_folds() -> tuple[list[int], list[dict]]:
    doc = json.loads((config.RESULTS_DIR / "folds.json").read_text())
    return doc["slice_index"], doc["folds"]


def load_pool(pool: list[int]):
    df, img, msk, _ = common.load_all()
    sub = df.set_index("index").loc[pool]
    return df, img, msk, sub


def build_features(levels, pool, df, img, hyper, n_jobs: int) -> dict[str, np.ndarray]:
    """Feature matrix per condition, cached in-process by level name."""
    out = {}
    for level in levels:
        if level in _FEATURE_CACHE:
            out[level] = _FEATURE_CACHE[level]
            continue
        method, R, snr = level_spec(level)
        if method == "original":
            X = np.stack([common.feature(img[i]) for i in pool])
        else:
            params = common.params_for(hyper, method, R, snr)

            def one(i, method=method, R=R, snr=snr, params=params):
                xh, _ = common.reconstruct(img[i], i, method, R, snr, params)
                return common.feature(xh)

            X = np.stack(Parallel(n_jobs=n_jobs)(delayed(one)(i) for i in pool))
        _FEATURE_CACHE[level] = X
        out[level] = X
        print(f"  features {level}: {X.shape}", flush=True)
    return out


# --------------------------------------------------------------------------- metrics
def ba(y: np.ndarray, pred: np.ndarray) -> float:
    y = np.asarray(y)
    pos, neg = y == 1, y == -1
    if not pos.any() or not neg.any():
        return np.nan
    return float(0.5 * (np.mean(pred[pos] == 1) + np.mean(pred[neg] == -1)))


def clf_metrics(y: np.ndarray, dec: np.ndarray) -> dict:
    pred = np.where(dec >= 0, 1, -1)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == -1)))
    fn = int(np.sum((pred == -1) & (y == 1)))
    tn = int(np.sum((pred == -1) & (y == -1)))
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    f1p = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    f1n = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else np.nan
    auc = float(roc_auc_score(y, dec)) if len(np.unique(y)) == 2 else np.nan
    return dict(balanced_accuracy=float(0.5 * (sens + spec)), macro_f1=float(0.5 * (f1p + f1n)),
                sensitivity=float(sens), specificity=float(spec), auc=auc, tp=tp, fp=fp, fn=fn, tn=tn)


def metric_row(y: np.ndarray, dec: np.ndarray, **meta) -> dict:
    if dec is None or not np.isfinite(np.asarray(dec, dtype=float)).all():
        m = dict(balanced_accuracy=np.nan, macro_f1=np.nan, sensitivity=np.nan,
                 specificity=np.nan, auc=np.nan, tp=0, fp=0, fn=0, tn=0)
    else:
        m = clf_metrics(y, np.asarray(dec, dtype=float))
    return {**meta, **m}


def soft_counts(oof: pd.DataFrame, run_id: str, level: str, model: str, q: int | None = None) -> pd.DataFrame:
    d = oof[(oof.run_id == run_id) & (oof.level == level) & (oof.model == model)]
    if q is not None:
        d = d[d.q == q]
    if "decision" in d.columns:
        d = d[np.isfinite(d.decision.astype(float))]
    if d.empty:
        return pd.DataFrame(columns=["tp", "fp", "fn", "tn"])
    g = d.groupby("slice_index").agg(pid=("pid", "first"), y=("y_true", "first"),
                                     pp=("pred", lambda p: float(np.mean(np.asarray(p) == 1))))
    g["tp"] = (g.y == 1) * g.pp
    g["fn"] = (g.y == 1) * (1.0 - g.pp)
    g["fp"] = (g.y == -1) * g.pp
    g["tn"] = (g.y == -1) * (1.0 - g.pp)
    return g.groupby("pid")[["tp", "fp", "fn", "tn"]].sum()


# --------------------------------------------------------------------------- tuning
def apply_map(theta: np.ndarray, map_name: str, L: int) -> np.ndarray:
    if map_name == "zz":
        return fm.zz_map(theta, L=L)
    if map_name == "product":
        return fm.product_map(theta)
    raise ValueError(f"unknown map {map_name!r}")


def _means(cache: dict, C_grid, P_grid) -> dict:
    out = {}
    for C in C_grid:
        for p in P_grid:
            vals = [v for v in cache.get((C, p), []) if np.isfinite(v)]
            out[(C, p)] = float(np.mean(vals)) if vals else -np.inf
    return out


def _argbest(means: dict, C_grid, P_grid):
    best, val = None, -np.inf
    for C in C_grid:
        for p in P_grid:
            v = means.get((C, p), -np.inf)
            if v > val:
                best, val = (C, p), v
    return best, val


def _edge_value(grid, value, factor: float):
    lo, hi = min(grid), max(grid)
    if value == lo:
        return lo / factor, "low"
    if value == hi:
        return hi * factor, "high"
    return None, None


def _tune_with_edge(evaluate, C_grid, P_grid, p_factor: float, p_name: str):
    C_cur, P_cur = list(C_grid), list(P_grid)
    means = evaluate(C_cur, P_cur)
    best, best_val = _argbest(means, C_cur, P_cur)
    edge_hit, extensions = False, 0
    if best is not None:
        C_new, _ = _edge_value(C_cur, best[0], 10.0)
        if C_new is not None:
            C_cur = sorted(set(C_cur + [C_new]))
            edge_hit, extensions = True, extensions + 1
        P_new, _ = _edge_value(P_cur, best[1], p_factor)
        if P_new is not None:
            P_cur = sorted(set(P_cur + [P_new]))
            edge_hit, extensions = True, extensions + 1
        if extensions:
            means = evaluate(C_cur, P_cur)
            best, best_val = _argbest(means, C_cur, P_cur)
    still = best is not None and (best[0] in (min(C_cur), max(C_cur)) or best[1] in (min(P_cur), max(P_cur)))
    rec = dict(C=float(best[0]) if best else np.nan,
               **{p_name: float(best[1]) if best else np.nan},
               score=float(best_val), edge_hit=bool(edge_hit), extensions=int(extensions),
               still_at_edge=bool(still), grid_C=[float(v) for v in C_cur],
               grid_P=[float(v) for v in P_cur], n_evaluated=int(len(C_cur) * len(P_cur)))
    return rec, means


def _tune_one_param(evaluate, C_grid):
    C_cur = list(C_grid)
    means = evaluate(C_cur)
    best, best_val = None, -np.inf
    for C in C_cur:
        v = means.get(C, -np.inf)
        if v > best_val:
            best, best_val = C, v
    edge_hit, extensions = False, 0
    new, _ = _edge_value(C_cur, best, 10.0)
    if new is not None:
        C_cur = sorted(set(C_cur + [new]))
        edge_hit, extensions = True, 1
        means = evaluate(C_cur)
        best, best_val = None, -np.inf
        for C in C_cur:
            v = means.get(C, -np.inf)
            if v > best_val:
                best, best_val = C, v
    still = best in (min(C_cur), max(C_cur))
    rec = dict(C=float(best), score=float(best_val), edge_hit=bool(edge_hit),
               extensions=int(extensions), still_at_edge=bool(still),
               grid_C=[float(v) for v in C_cur], n_evaluated=int(len(C_cur)))
    return rec, means


def tune_qsvm(X, y, tr, inner, C_grid, s_grid, q: int, L: int, map_name: str):
    folds = []
    for itr, iva in inner:
        pca = pcam.PCA(n_components=q).fit(X[itr])
        folds.append((y[itr], y[iva], pca.transform(X[itr]), pca.transform(X[iva])))
    gram_cache, score_cache = {}, {}

    def gram_for(s, k):
        key = (s, k)
        if key not in gram_cache:
            ytr, yva, Ztr, Zva = folds[k]
            scaler = fm.AngleScaler(s).fit(Ztr)
            Phi_tr = apply_map(scaler.transform(Ztr), map_name, L)
            Phi_va = apply_map(scaler.transform(Zva), map_name, L)
            gram_cache[key] = (kn.gram(Phi_tr), kn.gram(Phi_va, Phi_tr))
        return gram_cache[key]

    def score(C, s):
        key = (C, s)
        if key not in score_cache:
            vals = []
            for k, (ytr, yva, _, _) in enumerate(folds):
                K_tr, K_va = gram_for(s, k)
                try:
                    m = svm.SVM_QP(C=C, kernel="precomputed").fit(K_tr, ytr)
                    if getattr(m, "status_", "optimal") != "optimal":
                        raise RuntimeError(f"QP status {m.status_}")
                    vals.append(ba(yva, m.predict(K_va)))
                except Exception:
                    vals.append(np.nan)
            score_cache[key] = vals
        return score_cache[key]

    def evaluate(Cg, Sg):
        for C in Cg:
            for s in Sg:
                score(C, s)
        return _means(score_cache, Cg, Sg)

    return _tune_with_edge(evaluate, list(C_grid), list(s_grid), 2.0, "s")


def tune_rbf(X, y, tr, inner, C_grid, g_grid, q: int):
    folds = []
    for itr, iva in inner:
        pca = pcam.PCA(n_components=q).fit(X[itr])
        folds.append((y[itr], y[iva], pca.transform(X[itr]), pca.transform(X[iva])))
    score_cache = {}

    def score(C, g):
        key = (C, g)
        if key not in score_cache:
            vals = []
            for k, (ytr, yva, Ztr, Zva) in enumerate(folds):
                gamma = svm.gamma_from_g(g, Ztr)
                try:
                    m = svm.SVM_QP(C=C, kernel="rbf", gamma=gamma).fit(Ztr, ytr)
                    vals.append(ba(yva, m.predict(Zva)))
                except Exception:
                    vals.append(np.nan)
            score_cache[key] = vals
        return score_cache[key]

    def evaluate(Cg, Gg):
        for C in Cg:
            for g in Gg:
                score(C, g)
        return _means(score_cache, Cg, Gg)

    return _tune_with_edge(evaluate, list(C_grid), list(g_grid), 10.0, "g")


def tune_linear(X, y, tr, inner, C_grid, q: int):
    folds = []
    for itr, iva in inner:
        pca = pcam.PCA(n_components=q).fit(X[itr])
        folds.append((y[itr], y[iva], pca.transform(X[itr]), pca.transform(X[iva])))
    score_cache = {}

    def score(C):
        if C not in score_cache:
            vals = []
            for ytr, yva, Ztr, Zva in folds:
                try:
                    m = svm.SVM_QP(C=C, kernel="linear").fit(Ztr, ytr)
                    vals.append(ba(yva, m.predict(Zva)))
                except Exception:
                    vals.append(np.nan)
            score_cache[C] = vals
        return score_cache[C]

    def evaluate(Cg):
        for C in Cg:
            score(C)
        return {C: (float(np.mean([v for v in score_cache[C] if np.isfinite(v)]))
                    if any(np.isfinite(v) for v in score_cache[C]) else -np.inf) for C in Cg}

    return _tune_one_param(evaluate, list(C_grid))


# --------------------------------------------------------------------------- fit / evaluate
def fit_eval_qsvm(X, y, tr, te, q: int, L: int, map_name: str, C: float, s: float):
    pca = pcam.PCA(n_components=q).fit(X[tr])
    Ztr, Zte = pca.transform(X[tr]), pca.transform(X[te])
    scaler = fm.AngleScaler(s).fit(Ztr)
    Phi_tr = apply_map(scaler.transform(Ztr), map_name, L)
    Phi_te = apply_map(scaler.transform(Zte), map_name, L)
    K_tr = kn.gram(Phi_tr)
    K_te = kn.gram(Phi_te, Phi_tr)
    try:
        m = svm.SVM_QP(C=C, kernel="precomputed").fit(K_tr, y[tr])
        if getattr(m, "status_", "optimal") != "optimal":
            raise RuntimeError(f"QP status {m.status_}")
        dec, status = m.decision_function(K_te), "ok"
    except Exception as exc:
        dec, status, m = np.full(len(te), np.nan), f"failed: {type(exc).__name__}: {exc}", None
    return dict(dec=dec, pca=pca, K_tr=K_tr, K_te=K_te, m=m, status=status,
                pca_var=float(np.sum(pca.explained_variance_ratio_[:q])))


def fit_eval_rbf(X, y, tr, te, q: int, C: float, g: float):
    pca = pcam.PCA(n_components=q).fit(X[tr])
    Ztr, Zte = pca.transform(X[tr]), pca.transform(X[te])
    gamma = svm.gamma_from_g(g, Ztr)
    try:
        m = svm.SVM_QP(C=C, kernel="rbf", gamma=gamma).fit(Ztr, y[tr])
        dec, status = m.decision_function(Zte), "ok"
    except Exception as exc:
        dec, status, m = np.full(len(te), np.nan), f"failed: {type(exc).__name__}: {exc}", None
    return dict(dec=dec, pca=pca, m=m, status=status, gamma=gamma,
                pca_var=float(np.sum(pca.explained_variance_ratio_[:q])))


def fit_eval_linear(X, y, tr, te, q: int, C: float):
    pca = pcam.PCA(n_components=q).fit(X[tr])
    Ztr, Zte = pca.transform(X[tr]), pca.transform(X[te])
    try:
        m = svm.SVM_QP(C=C, kernel="linear").fit(Ztr, y[tr])
        dec, status = m.decision_function(Zte), "ok"
    except Exception as exc:
        dec, status, m = np.full(len(te), np.nan), f"failed: {type(exc).__name__}: {exc}", None
    return dict(dec=dec, pca=pca, m=m, status=status,
                pca_var=float(np.sum(pca.explained_variance_ratio_[:q])))


def _diag_row(K_tr, ytr, **meta):
    rep = kn.psd_report(K_tr)
    off = K_tr[~np.eye(len(K_tr), dtype=bool)]
    return dict(**meta, min_eig=rep["min_eig"], max_eig=rep["max_eig"], rank=rep["rank"],
                effective_rank=rep["effective_rank"], offdiag_mean=float(off.mean()),
                offdiag_var=float(off.var()), kta=kn.kernel_target_alignment(K_tr, ytr),
                spectrum=[float(v) for v in np.linalg.eigvalsh(0.5 * (K_tr + K_tr.T))])


# --------------------------------------------------------------------------- one cell
def run_cell(run_id: str, family: str, levels, X_by_level, y, pids, sidx, folds,
             q: int, L: int, map_name: str, model_kind: str, re_tune: bool,
             fixed_params: dict | None = None, run_rbf: bool = True,
             diagnostics: bool = False, s_grid: list[float] | None = None):
    rows, tuning, oof, diag = [], [], [], []
    s_grid = S_GRID if s_grid is None else [float(v) for v in s_grid]
    for fo in folds:
        tr, te = np.array(fo["train"]), np.array(fo["test"])
        for level in levels:
            X = X_by_level[level]
            if model_kind == "linear":
                if re_tune:
                    best, _ = tune_linear(X, y, tr, fo["inner"], C_GRID, q)
                else:
                    best = fixed_params[(level, fo["repeat"], fo["fold"], "linear")]
                res = fit_eval_linear(X, y, tr, te, q, best["C"])
                meta = dict(run_id=run_id, family=family, q=q, L=L, map=map_name,
                            level=level, model="linear", repeat=fo["repeat"], fold=fo["fold"],
                            n_train=len(tr), n_test=len(te), C=best["C"], s=np.nan, g=np.nan,
                            pca_var_retained=res["pca_var"], status=res["status"])
                rows.append(metric_row(y[te], res["dec"], **meta))
                for s, d in zip(te, res["dec"]):
                    oof.append(dict(run_id=run_id, family=family, q=q, L=L, map=map_name,
                                    level=level, model="linear", repeat=fo["repeat"], fold=fo["fold"],
                                    slice_index=int(sidx[s]), pid=pids[s], y_true=int(y[s]),
                                    decision=float(d), pred=1 if np.isfinite(d) and d >= 0 else (-1 if np.isfinite(d) else np.nan)))
                tuning.append(dict(run_id=run_id, family=family, q=q, L=L, map=map_name,
                                   level=level, model="linear", repeat=fo["repeat"], fold=fo["fold"],
                                   re_tune=bool(re_tune), **best))
                continue

            if re_tune:
                best_q, _ = tune_qsvm(X, y, tr, fo["inner"], C_GRID, s_grid, q, L, map_name)
                best_r = tune_rbf(X, y, tr, fo["inner"], C_GRID, G_GRID, q)[0] if run_rbf else None
            else:
                best_q = fixed_params[(level, fo["repeat"], fo["fold"], "qsvm")]
                best_r = fixed_params[(level, fo["repeat"], fo["fold"], "rbf")] if run_rbf else None

            res_q = fit_eval_qsvm(X, y, tr, te, q, L, map_name, best_q["C"], best_q["s"])
            meta_q = dict(run_id=run_id, family=family, q=q, L=L, map=map_name,
                          level=level, model="qsvm", repeat=fo["repeat"], fold=fo["fold"],
                          n_train=len(tr), n_test=len(te), C=best_q["C"], s=best_q["s"], g=np.nan,
                          pca_var_retained=res_q["pca_var"], status=res_q["status"])
            rows.append(metric_row(y[te], res_q["dec"], **meta_q))
            for s, d in zip(te, res_q["dec"]):
                oof.append(dict(run_id=run_id, family=family, q=q, L=L, map=map_name,
                                level=level, model="qsvm", repeat=fo["repeat"], fold=fo["fold"],
                                slice_index=int(sidx[s]), pid=pids[s], y_true=int(y[s]),
                                decision=float(d), pred=1 if np.isfinite(d) and d >= 0 else (-1 if np.isfinite(d) else np.nan)))
            tuning.append(dict(run_id=run_id, family=family, q=q, L=L, map=map_name,
                               level=level, model="qsvm", repeat=fo["repeat"], fold=fo["fold"],
                               re_tune=bool(re_tune), **best_q))
            if diagnostics:
                diag.append(_diag_row(res_q["K_tr"], y[tr], run_id=run_id, family=family, q=q, L=L,
                                      map=map_name, level=level, repeat=fo["repeat"], fold=fo["fold"],
                                      balanced_accuracy=rows[-1]["balanced_accuracy"]))

            if run_rbf:
                res_r = fit_eval_rbf(X, y, tr, te, q, best_r["C"], best_r["g"])
                meta_r = dict(run_id=run_id, family=family, q=q, L=L, map=map_name,
                              level=level, model="rbf", repeat=fo["repeat"], fold=fo["fold"],
                              n_train=len(tr), n_test=len(te), C=best_r["C"], s=np.nan, g=best_r["g"],
                              pca_var_retained=res_r["pca_var"], status=res_r["status"])
                rows.append(metric_row(y[te], res_r["dec"], **meta_r))
                for s, d in zip(te, res_r["dec"]):
                    oof.append(dict(run_id=run_id, family=family, q=q, L=L, map=map_name,
                                    level=level, model="rbf", repeat=fo["repeat"], fold=fo["fold"],
                                    slice_index=int(sidx[s]), pid=pids[s], y_true=int(y[s]),
                                    decision=float(d), pred=1 if np.isfinite(d) and d >= 0 else (-1 if np.isfinite(d) else np.nan)))
                tuning.append(dict(run_id=run_id, family=family, q=q, L=L, map=map_name,
                                   level=level, model="rbf", repeat=fo["repeat"], fold=fo["fold"],
                                   re_tune=bool(re_tune), **best_r))
    return rows, tuning, oof, diag


# --------------------------------------------------------------------------- protocol B
def run_protocol_b(levels, X_by_level, y, pids, sidx, folds, q, L, map_name, primary_params):
    rows, tuning, oof = [], [], []
    for fo in folds:
        tr, te = np.array(fo["train"]), np.array(fo["test"])
        Xo = X_by_level["original"]
        pca = pcam.PCA(n_components=q).fit(Xo[tr])
        Ztr = pca.transform(Xo[tr])
        rec_q = primary_params[("original", fo["repeat"], fo["fold"], "qsvm")]
        rec_r = primary_params[("original", fo["repeat"], fo["fold"], "rbf")]
        scaler = fm.AngleScaler(rec_q["s"]).fit(Ztr)
        Phi_tr = apply_map(scaler.transform(Ztr), map_name, L)
        K_tr = kn.gram(Phi_tr)
        try:
            m_q = svm.SVM_QP(C=rec_q["C"], kernel="precomputed").fit(K_tr, y[tr])
            status_q = "ok" if getattr(m_q, "status_", "optimal") == "optimal" else f"failed: QP status {m_q.status_}"
        except Exception as exc:
            m_q, status_q = None, f"failed: {type(exc).__name__}: {exc}"
        try:
            m_r = svm.SVM_QP(C=rec_r["C"], kernel="rbf",
                             gamma=svm.gamma_from_g(rec_r["g"], Ztr)).fit(Ztr, y[tr])
            status_r = "ok"
        except Exception as exc:
            m_r, status_r = None, f"failed: {type(exc).__name__}: {exc}"

        for level in levels:
            Zte = pca.transform(X_by_level[level][te])
            if m_q is None:
                dec_q = np.full(len(te), np.nan)
            else:
                dec_q = m_q.decision_function(kn.gram(apply_map(scaler.transform(Zte), map_name, L), Phi_tr))
            if m_r is None:
                dec_r = np.full(len(te), np.nan)
            else:
                dec_r = m_r.decision_function(Zte)
            for model, dec, status, rec in (("qsvm", dec_q, status_q, rec_q), ("rbf", dec_r, status_r, rec_r)):
                meta = dict(run_id="X7", family="exploratory", q=q, L=L, map=map_name,
                            level=level, model=model, repeat=fo["repeat"], fold=fo["fold"],
                            n_train=len(tr), n_test=len(te), C=rec["C"],
                            s=rec.get("s", np.nan), g=rec.get("g", np.nan),
                            pca_var_retained=float(np.sum(pca.explained_variance_ratio_[:q])),
                            status=status, protocol="B")
                rows.append(metric_row(y[te], dec, **meta))
                for s, d in zip(te, dec):
                    oof.append(dict(run_id="X7", family="exploratory", q=q, L=L, map=map_name,
                                    level=level, model=model, repeat=fo["repeat"], fold=fo["fold"],
                                    slice_index=int(sidx[s]), pid=pids[s], y_true=int(y[s]),
                                    decision=float(d), pred=1 if np.isfinite(d) and d >= 0 else (-1 if np.isfinite(d) else np.nan)))
                tuning.append({**rec, "run_id": "X7", "family": "exploratory", "q": q, "L": L,
                               "map": map_name, "level": level, "model": model,
                               "repeat": fo["repeat"], "fold": fo["fold"],
                               "re_tune": False, "protocol": "B"})
    return rows, tuning, oof


# --------------------------------------------------------------------------- shot noise
def _shot_noise_cross(K: np.ndarray, S: int, rng: np.random.Generator) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    return rng.binomial(int(S), np.clip(K, 0.0, 1.0)) / float(S)


def run_shot_noise(levels, X_by_level, y, pids, sidx, folds, q, L, map_name, primary_params):
    diag, rows = [], []
    for fo in folds:
        tr, te = np.array(fo["train"]), np.array(fo["test"])
        fold_index = int(fo["repeat"] * config.OUTER_FOLDS + fo["fold"])
        for level in levels:
            rec = primary_params[(level, fo["repeat"], fo["fold"], "qsvm")]
            exact = fit_eval_qsvm(X_by_level[level], y, tr, te, q, L, map_name, rec["C"], rec["s"])
            if exact["status"] != "ok":
                continue
            for S in SHOT_S:
                for draw in range(SHOT_DRAWS):
                    rng = np.random.default_rng(np.random.SeedSequence(
                        [config.GLOBAL_SEED, 81, X8_RUN_ID, fold_index, draw]))
                    K_tr_n = kn.shot_noise(exact["K_tr"], S, rng)
                    K_te_n = _shot_noise_cross(exact["K_te"], S, rng)
                    for variant in ("raw", "psd_project"):
                        K_tr_v = kn.psd_project(K_tr_n) if variant == "psd_project" else K_tr_n
                        rep = kn.psd_report(K_tr_v)
                        diag_dev = float(np.max(np.abs(np.diag(K_tr_v) - 1.0)))
                        kta = kn.kernel_target_alignment(K_tr_v, y[tr])
                        for solver, cls in (("qp", svm.SVM_QP), ("smo", svm.SVM_SMO)):
                            try:
                                m = cls(C=rec["C"], kernel="precomputed").fit(K_tr_v, y[tr])
                                if solver == "qp" and getattr(m, "status_", "optimal") != "optimal":
                                    raise RuntimeError(f"QP status {m.status_}")
                                if solver == "smo" and getattr(m, "hit_max_iter_", False):
                                    status = "max_iter"
                                else:
                                    status = "ok"
                                dec = m.decision_function(K_te_n)
                                val = ba(y[te], np.where(dec >= 0, 1, -1)) if np.isfinite(dec).all() else np.nan
                            except Exception as exc:
                                status, val = f"failed: {type(exc).__name__}: {exc}", np.nan
                            diag.append(dict(run_id="X8", family="exploratory", q=q, L=L, map=map_name,
                                             level=level, repeat=fo["repeat"], fold=fo["fold"],
                                             S=int(S), draw=int(draw), variant=variant, solver=solver,
                                             status=status, balanced_accuracy=val,
                                             min_eig=rep["min_eig"], effective_rank=rep["effective_rank"],
                                             kta=kta, diag_deviation=diag_dev))
    return diag


# --------------------------------------------------------------------------- analysis
def _mde(d: np.ndarray, n_train: float, n_test: float, alpha: float, power: float = 0.80) -> float:
    J = len(d)
    if J < 2:
        return np.nan
    s_d = float(np.std(d, ddof=1))
    factor = 1.0 / J + n_test / n_train
    return float((sps.t.ppf(1.0 - alpha / 2.0, J - 1) + sps.t.ppf(power, J - 1)) * np.sqrt(factor * s_d ** 2))


def primary_analysis(rows: pd.DataFrame, oof: pd.DataFrame, levels):
    tests = []
    for test_id, level in enumerate(levels):
        fa = rows[(rows.run_id == "primary") & (rows.q == 8) & (rows.level == level) &
                  (rows.model == "qsvm")].sort_values(["repeat", "fold"])
        fb = rows[(rows.run_id == "primary") & (rows.q == 8) & (rows.level == level) &
                  (rows.model == "rbf")].sort_values(["repeat", "fold"])
        d = fa.balanced_accuracy.to_numpy(dtype=float) - fb.balanced_accuracy.to_numpy(dtype=float)
        finite = np.isfinite(d)
        J_used = int(finite.sum())
        if J_used >= 2:
            nb = stats.nadeau_bengio_ttest(d[finite], float(fa.n_train.mean()), float(fa.n_test.mean()))
        else:
            nb = dict(mean=np.nan, t=np.nan, df=np.nan, p=np.nan, var=np.nan)
        ca, cb = soft_counts(oof, "primary", level, "qsvm", q=8), soft_counts(oof, "primary", level, "rbf", q=8)
        pids = ca.index.intersection(cb.index)
        if len(pids) >= 2:
            ci = stats.paired_diff_ci(ca.loc[pids].to_numpy(), cb.loc[pids].to_numpy(),
                                      "balanced_accuracy", B=config.BOOT_B, seed_keys=(41, test_id))
        else:
            ci = dict(point=np.nan, lo=np.nan, hi=np.nan)
        n_failed = int((fa.status != "ok").sum() + (fb.status != "ok").sum())
        tests.append(dict(id=test_id, level=level, metric="balanced_accuracy",
                          mean_diff_folds=float(np.nanmean(d)) if J_used else np.nan,
                          t=nb["t"], df=nb["df"], p_nb=nb["p"], J=len(d), J_used=J_used,
                          n_failed=n_failed, boot_point=ci["point"], ci_lo=ci["lo"], ci_hi=ci["hi"],
                          n_patients=int(len(pids)),
                          mde_alpha_0_05=_mde(d[finite], float(fa.n_train.mean()), float(fa.n_test.mean()), 0.05),
                          mde_alpha_0_0125=_mde(d[finite], float(fa.n_train.mean()), float(fa.n_test.mean()), 0.0125)))
    pvals = [t["p_nb"] for t in tests]
    adj = stats.holm(pvals) if all(np.isfinite(pvals)) else [np.nan] * len(tests)
    for t, p in zip(tests, adj):
        t["p_holm"] = float(p)
        evaluated = bool(np.isfinite(p) and np.isfinite(t["ci_lo"]) and np.isfinite(t["ci_hi"]))
        sig_p = bool(evaluated and p < config.ALPHA)
        sig_ci = bool(evaluated and not (t["ci_lo"] <= 0 <= t["ci_hi"]))
        if not evaluated:
            t["claim"] = "not evaluated"
        else:
            t["claim"] = "significant" if sig_p and sig_ci else ("inconclusive" if sig_p != sig_ci else "not significant")
    return tests


def cell_table(rows: pd.DataFrame, oof: pd.DataFrame, run_id: str, q: int, levels):
    out = []
    for level in levels:
        for model in ("qsvm", "rbf"):
            sub = rows[(rows.run_id == run_id) & (rows.q == q) & (rows.level == level) & (rows.model == model)]
            if sub.empty:
                continue
            pc = soft_counts(oof, run_id, level, model, q=q)
            ci = stats.cell_ci(pc.to_numpy(), "balanced_accuracy", B=config.BOOT_B, seed_keys=(43, len(out)))
            out.append(dict(level=level, model=model, n_folds=int(len(sub)),
                            mean_ba=float(sub.balanced_accuracy.mean()),
                            sd_ba=float(sub.balanced_accuracy.std(ddof=1)) if len(sub) > 1 else np.nan,
                            ci_lo=ci["lo"], ci_hi=ci["hi"], n_patients=int(len(pc))))
    return out


def summarize_run(rows: pd.DataFrame, oof: pd.DataFrame, run_id: str, q: int, levels,
                  model: str = "qsvm", rbf_run_id: str | None = None, rbf_q: int | None = None,
                  seed_id: int = 1):
    out = []
    for level in levels:
        sub = rows[(rows.run_id == run_id) & (rows.q == q) & (rows.level == level) & (rows.model == model)]
        if sub.empty:
            continue
        pc = soft_counts(oof, run_id, level, model, q=q)
        ci = stats.cell_ci(pc.to_numpy(), "balanced_accuracy", B=config.BOOT_B, seed_keys=(42, seed_id))
        row = dict(run_id=run_id, q=q, level=level, model=model, n_folds=int(len(sub)),
                   mean_ba=float(sub.balanced_accuracy.mean()),
                   sd_ba=float(sub.balanced_accuracy.std(ddof=1)) if len(sub) > 1 else np.nan,
                   ci_lo=ci["lo"], ci_hi=ci["hi"], n_patients=int(len(pc)))
        if rbf_run_id is not None:
            pc_b = soft_counts(oof, rbf_run_id, level, "rbf", q=(rbf_q if rbf_q is not None else q))
            pids = pc.index.intersection(pc_b.index)
            if len(pids) >= 2:
                dci = stats.paired_diff_ci(pc.loc[pids].to_numpy(), pc_b.loc[pids].to_numpy(),
                                           "balanced_accuracy", B=config.BOOT_B, seed_keys=(42, seed_id))
                row.update(diff_mean=dci["point"], diff_lo=dci["lo"], diff_hi=dci["hi"],
                           n_patients_diff=int(len(pids)))
        out.append(row)
    return out


def summarize_x8(diag):
    if not diag:
        return []
    df = pd.DataFrame(diag)
    out = []
    for keys, g in df.groupby(["level", "S", "variant", "solver"], dropna=False):
        out.append(dict(run_id="X8", level=keys[0], S=int(keys[1]), variant=keys[2], solver=keys[3],
                        n=int(len(g)), n_failed=int((g.status != "ok").sum()),
                        mean_ba=float(g.balanced_accuracy.mean()),
                        sd_ba=float(g.balanced_accuracy.std(ddof=1)) if len(g) > 1 else np.nan,
                        mean_min_eig=float(g.min_eig.mean()), mean_effective_rank=float(g.effective_rank.mean()),
                        mean_kta=float(g.kta.mean()), mean_diag_deviation=float(g.diag_deviation.mean())))
    return out


def summarize_x11(diag):
    if not diag:
        return []
    df = pd.DataFrame(diag)
    out = []
    for (q, level), g in df.groupby(["q", "level"]):
        out.append(dict(q=int(q), level=level, n=int(len(g)),
                        min_eig_mean=float(g.min_eig.mean()), min_eig_min=float(g.min_eig.min()),
                        max_eig_mean=float(g.max_eig.mean()), effective_rank_mean=float(g.effective_rank.mean()),
                        offdiag_mean=float(g.offdiag_mean.mean()), offdiag_var=float(g.offdiag_var.mean()),
                        kta_mean=float(g.kta.mean()), ba_mean=float(g.balanced_accuracy.mean()),
                        ba_sd=float(g.balanced_accuracy.std(ddof=1)) if len(g) > 1 else np.nan))
    return out


# --------------------------------------------------------------------------- writing
def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json(path: Path, obj):
    path.write_text(json.dumps(_jsonable(obj), indent=2, allow_nan=False) + "\n")


def _param_lookup(tuning, run_id: str):
    out = {}
    for r in tuning:
        if r["run_id"] == run_id:
            out[(r["level"], r["repeat"], r["fold"], r["model"])] = r
    return out


# --------------------------------------------------------------------------- smoke
def run_smoke(prereg, amendment_sha, folds, y, pids, sidx, pool, df, img, hyper, n_jobs,
              s_grid, fold_index=0):
    fold = [fo for fo in folds if fo["repeat"] == 0 and fo["fold"] == fold_index]
    if not fold:
        raise SystemExit(f"no repeat-0 fold {fold_index}")
    cases = [
        ("smoke_X5", ["original", common.cond_name("M0", 8, 25)], 2, "zz"),
        ("smoke_X6", [common.cond_name("M1", 4, math.inf), common.cond_name("M2", 4, math.inf)], 2, "zz"),
    ]
    all_levels = [lv for _, levels, _, _ in cases for lv in levels]
    for level in all_levels:
        method, R, snr = level_spec(level)
        if method != "original" and R == PRIMARY_R and snr == PRIMARY_SNR:
            raise SystemExit(f"smoke would touch the primary cell: {level}")
    X_by_level = build_features(all_levels, pool, df, img, hyper, n_jobs)
    rows, tuning = [], []
    for run_id, levels, L, map_name in cases:
        print(f"smoke {run_id}: {levels}", flush=True)
        r, t, _, _ = run_cell(run_id, "smoke", levels, X_by_level, y, pids, sidx, fold,
                              q=8, L=L, map_name=map_name, model_kind="qsvm",
                              re_tune=True, run_rbf=True, diagnostics=False, s_grid=s_grid)
        rows += r
        tuning += t
    out = dict(mode="smoke", written_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               runner_sha256=sha256_file(Path(__file__).resolve()),
               prereg_sha256=sha256_file(PREREG_PATH),
               amendment_sha256=amendment_sha,
               prereg_git_head=prereg["code"]["git_head"],
               s_grid=[float(v) for v in s_grid],
               fold=dict(repeat=0, fold=fold_index),
               n_jobs=n_jobs, rows=rows, tuning=tuning,
               edge_rule_interpretation=EDGE_NOTE,
               note="non-primary cells only; no primary analysis is computed")
    write_json(config.RESULTS_DIR / "E9_smoke.json", out)
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "E9_smoke_folds.csv", index=False)
    write_json(config.RESULTS_DIR / "E9_smoke_tuning.json", tuning)
    df_rows = pd.DataFrame(rows)
    print("\nsmoke summary")
    print(df_rows[["run_id", "level", "model", "C", "s", "g", "balanced_accuracy", "status"]].to_string(index=False))
    print(f"\nwrote E9_smoke.json, E9_smoke_folds.csv, E9_smoke_tuning.json ({len(rows)} rows)")
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--primary", action="store_true")
    ap.add_argument("--exploratory", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--fold", type=int, default=0, help="smoke fold index within repeat 0")
    a = ap.parse_args()
    if not any([a.smoke, a.primary, a.exploratory, a.all]):
        ap.error("choose --smoke, --primary, --exploratory or --all")

    config.ensure_dirs()
    t0 = time.time()
    prereg = verify_prereg()
    amendment, amendment_sha = verify_amendment(prereg)
    s_grid = amended_s_grid(amendment)
    print(f"amendment 1: s grid {s_grid}", flush=True)
    pool, folds = load_folds()
    df, img, msk, sub = load_pool(pool)
    y = sub.y.to_numpy().astype(int)
    pids = sub.pid.to_numpy()
    sidx = np.array(pool)
    hyper = common.load_hyper()
    print(f"cohort: {len(pool)} slices, {sub.pid.nunique()} patients, {len(folds)} folds", flush=True)

    if a.smoke:
        run_smoke(prereg, amendment_sha, folds, y, pids, sidx, pool, df, img, hyper,
                  a.n_jobs, s_grid, a.fold)
        print(f"smoke done in {time.time() - t0:.1f}s")
        return

    if a.exploratory and not (a.all or (config.RESULTS_DIR / "E9_tuning.json").exists()):
        raise SystemExit("--exploratory needs the primary outputs; run --primary first or use --all")

    primary_rows, primary_tuning, primary_oof, primary_diag = [], [], [], []
    if a.primary or a.all:
        print("primary: building features", flush=True)
        X_primary = build_features(PRIMARY_LEVELS, pool, df, img, hyper, a.n_jobs)
        print("primary: 15 folds", flush=True)
        out = Parallel(n_jobs=a.n_jobs)(
            delayed(run_cell)("primary", "primary", PRIMARY_LEVELS, X_primary, y, pids, sidx, [fo],
                              q=8, L=2, map_name="zz", model_kind="qsvm", re_tune=True,
                              run_rbf=True, diagnostics=True, s_grid=s_grid)
            for fo in folds)
        for r, t, o, d in out:
            primary_rows += r
            primary_tuning += t
            primary_oof += o
            primary_diag += d
        rows_df = pd.DataFrame(primary_rows)
        oof_df = pd.DataFrame(primary_oof)
        tests = primary_analysis(rows_df, oof_df, PRIMARY_LEVELS)
        table = cell_table(rows_df, oof_df, "primary", 8, PRIMARY_LEVELS)
        edge_summary = dict(
            n_qsvm_edge_hits=int(sum(t["edge_hit"] for t in primary_tuning if t["model"] == "qsvm")),
            n_rbf_edge_hits=int(sum(t["edge_hit"] for t in primary_tuning if t["model"] == "rbf")),
            n_still_at_edge=int(sum(t["still_at_edge"] for t in primary_tuning)),
            n_extensions=int(sum(t["extensions"] for t in primary_tuning)))
        primary = dict(
            experiment="E9", mode="primary",
            written_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            runner_sha256=sha256_file(Path(__file__).resolve()),
            prereg_sha256=sha256_file(PREREG_PATH),
            amendment_sha256=amendment_sha,
            s_grid=[float(v) for v in s_grid],
            prereg_git_head=prereg["code"]["git_head"],
            prereg_finalized_utc=prereg.get("finalized_utc"),
            config_hash=config.config_hash(),
            cohort=dict(n_slices=int(len(pool)), n_patients=int(sub.pid.nunique()),
                        slices_by_label={str(k): int(v) for k, v in sub.y.value_counts().sort_index().items()},
                        patients_by_label={str(k): int(v) for k, v in sub.groupby("y").pid.nunique().items()}),
            folds=dict(J=len(folds), outer=config.OUTER_FOLDS, repeats=config.OUTER_REPEATS,
                       inner=config.INNER_FOLDS, mean_n_train=float(rows_df.n_train.mean()),
                       mean_n_test=float(rows_df.n_test.mean()),
                       n_test_over_n_train=float(rows_df.n_test.mean() / rows_df.n_train.mean())),
            primary_family=dict(tests=tests, n_tests=len(tests), alpha=config.ALPHA,
                                multiplicity="Holm-Bonferroni over the four primary p-values",
                                significance_rule="Holm p < 0.05 AND patient-clustered bootstrap 95% CI excludes 0; exactly one gate -> inconclusive"),
            cell_table=table, tuning_summary=edge_summary,
            edge_rule_interpretation=EDGE_NOTE,
            outputs=dict(primary="results/E9_primary.json", folds="results/E9_folds.csv",
                         tuning="results/E9_tuning.json", diagnostics="results/E9_diagnostics.json",
                         exploratory="results/E9_exploratory.csv", oof="results/E9_oof.csv"),
            notes=["No quantum speedup is claimed; all kernels are exact classical statevector simulations.",
                   "The bootstrap resamples patients, not slices; B=10000; seeds SeedSequence([2026,41,test_id]).",
                   "MDE values are post hoc sensitivity descriptions and do not enter the decision rule."])
        write_json(config.RESULTS_DIR / "E9_primary.json", primary)
        pd.DataFrame(primary_rows).to_csv(config.RESULTS_DIR / "E9_folds.csv", index=False)
        pd.DataFrame(primary_oof).to_csv(config.RESULTS_DIR / "E9_oof.csv", index=False)
        write_json(config.RESULTS_DIR / "E9_tuning.json",
                   dict(primary=primary_tuning, exploratory=[], edge_rule_interpretation=EDGE_NOTE,
                        s_grid=[float(v) for v in s_grid], amendment_sha256=amendment_sha))
        write_json(config.RESULTS_DIR / "E9_diagnostics.json",
                   dict(primary=primary_diag, x8=[], x11=[], x11_summary=[],
                        s_grid=[float(v) for v in s_grid], amendment_sha256=amendment_sha))
        print(pd.DataFrame(tests).to_string(index=False), flush=True)
        print(f"primary done in {time.time() - t0:.1f}s", flush=True)

    if a.exploratory or a.all:
        if not (a.primary or a.all):
            primary = json.loads((config.RESULTS_DIR / "E9_primary.json").read_text())
            primary_tuning = json.loads((config.RESULTS_DIR / "E9_tuning.json").read_text())["primary"]
            primary_diag = json.loads((config.RESULTS_DIR / "E9_diagnostics.json").read_text())["primary"]
            primary_rows = pd.read_csv(config.RESULTS_DIR / "E9_folds.csv").to_dict("records")
            primary_oof = pd.read_csv(config.RESULTS_DIR / "E9_oof.csv").to_dict("records")
        primary_params = _param_lookup(primary_tuning, "primary")
        X_primary = build_features(PRIMARY_LEVELS, pool, df, img, hyper, a.n_jobs)
        X_r8 = build_features(["original"] + [common.cond_name(m, 8, 25) for m in common.METHODS],
                              pool, df, img, hyper, a.n_jobs)
        X_inf = build_features(["original"] + [common.cond_name(m, 4, math.inf) for m in common.METHODS],
                               pool, df, img, hyper, a.n_jobs)

        exp_rows, exp_tuning, exp_oof, exp_diag = [], [], [], []
        summary = []

        def _rows():
            """All rows so far, primary included: X2/X3 compare against primary."""
            return pd.DataFrame(primary_rows + exp_rows)

        def _oof():
            return pd.DataFrame(primary_oof + exp_oof)

        def _run(run_id, levels, X, q, L, map_name, model_kind="qsvm", re_tune=True,
                 run_rbf=True, diagnostics=False):
            print(f"{run_id}: q={q} L={L} map={map_name} levels={levels}", flush=True)
            out = Parallel(n_jobs=a.n_jobs)(
                delayed(run_cell)(run_id, "exploratory", levels, X, y, pids, sidx, [fo],
                                  q=q, L=L, map_name=map_name, model_kind=model_kind,
                                  re_tune=re_tune, run_rbf=run_rbf, diagnostics=diagnostics,
                                  s_grid=s_grid)
                for fo in folds)
            for r, t, o, d in out:
                exp_rows.extend(r); exp_tuning.extend(t); exp_oof.extend(o); exp_diag.extend(d)

        # X1: q sweep, re-tuned, paired RBF
        for q in (4, 6):
            _run("X1", PRIMARY_LEVELS, X_primary, q, 2, "zz", run_rbf=True, diagnostics=True)
            summary += summarize_run(_rows(), _oof(), "X1", q,
                                     PRIMARY_LEVELS, rbf_run_id="X1", seed_id=1)
        # X2: L=1, q=8; RBF control is the primary control (same features)
        _run("X2", PRIMARY_LEVELS, X_primary, 8, 1, "zz", run_rbf=False)
        summary += summarize_run(_rows(), _oof(), "X2", 8,
                                 PRIMARY_LEVELS, rbf_run_id="primary", rbf_q=8, seed_id=2)
        # X3: product-state kernel, q=8, L=1; RBF control is the primary control
        _run("X3", PRIMARY_LEVELS, X_primary, 8, 1, "product", run_rbf=False)
        summary += summarize_run(_rows(), _oof(), "X3", 8,
                                 PRIMARY_LEVELS, rbf_run_id="primary", rbf_q=8, seed_id=3)
        # X4: linear SVM on the same 8 PCA features
        _run("X4", PRIMARY_LEVELS, X_primary, 8, 2, "zz", model_kind="linear", run_rbf=False)
        summary += summarize_run(_rows(), _oof(), "X4", 8,
                                 PRIMARY_LEVELS, model="linear", seed_id=4)
        # X5: R=8, paired RBF
        levels_r8 = ["original"] + [common.cond_name(m, 8, 25) for m in common.METHODS]
        _run("X5", levels_r8, X_r8, 8, 2, "zz", run_rbf=True)
        summary += summarize_run(_rows(), _oof(), "X5", 8,
                                 levels_r8, rbf_run_id="X5", seed_id=5)
        # X6: noise-free, paired RBF
        levels_inf = ["original"] + [common.cond_name(m, 4, math.inf) for m in common.METHODS]
        _run("X6", levels_inf, X_inf, 8, 2, "zz", run_rbf=True)
        summary += summarize_run(_rows(), _oof(), "X6", 8,
                                 levels_inf, rbf_run_id="X6", seed_id=6)
        # X7: Protocol B, original-level model tested on every level
        print("X7: Protocol B", flush=True)
        r7, t7, o7 = run_protocol_b(PRIMARY_LEVELS, X_primary, y, pids, sidx, folds, 8, 2, "zz", primary_params)
        exp_rows += r7; exp_tuning += t7; exp_oof += o7
        summary += summarize_run(_rows(), _oof(), "X7", 8,
                                 PRIMARY_LEVELS, rbf_run_id="X7", seed_id=7)
        # X8: shot noise diagnostics
        print("X8: shot noise", flush=True)
        d8 = run_shot_noise(PRIMARY_LEVELS, X_primary, y, pids, sidx, folds, 8, 2, "zz", primary_params)
        exp_diag += d8
        summary += summarize_x8(d8)
        # X11: descriptive q sweep; q=4,6 reuse X1, q=8 reuses primary
        print("X11: descriptive q diagnostics", flush=True)
        for q in X11_QS:
            if q in (4, 6, 8):
                continue
            _run("X11", PRIMARY_LEVELS, X_primary, q, 2, "zz", run_rbf=False, diagnostics=True)
        x11_diag = list(primary_diag) + [d for d in exp_diag if d.get("run_id") in ("X1", "X11")]
        x11_summary = summarize_x11(x11_diag)
        summary += [dict(run_id="X11", q=int(r["q"]), level=r["level"], model="qsvm",
                         n_folds=int(r["n"]), mean_ba=r["ba_mean"], sd_ba=r["ba_sd"],
                         ci_lo=np.nan, ci_hi=np.nan, n_patients=np.nan,
                         note="descriptive kernel diagnostics; no hypothesis test")
                    for r in x11_summary]

        # Write exploratory outputs, preserving the primary rows in E9_folds.csv.
        all_rows = list(primary_rows) + exp_rows
        all_oof = list(primary_oof) + exp_oof
        pd.DataFrame(all_rows).to_csv(config.RESULTS_DIR / "E9_folds.csv", index=False)
        pd.DataFrame(all_oof).to_csv(config.RESULTS_DIR / "E9_oof.csv", index=False)
        write_json(config.RESULTS_DIR / "E9_tuning.json",
                   dict(primary=primary_tuning, exploratory=exp_tuning, edge_rule_interpretation=EDGE_NOTE,
                        s_grid=[float(v) for v in s_grid], amendment_sha256=amendment_sha))
        write_json(config.RESULTS_DIR / "E9_diagnostics.json",
                   dict(primary=primary_diag, x8=d8, x11=x11_diag, x11_summary=x11_summary,
                        edge_rule_interpretation=EDGE_NOTE,
                        s_grid=[float(v) for v in s_grid], amendment_sha256=amendment_sha))
        pd.DataFrame(summary).to_csv(config.RESULTS_DIR / "E9_exploratory.csv", index=False)
        print(f"exploratory done in {time.time() - t0:.1f}s", flush=True)
        print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
