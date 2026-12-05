"""Shared E4 pipeline for the post hoc follow-ups D5 and D6.

D5 and D6 must use exactly the E4 task, features, tuning and classifier.  An
earlier version of both scripts used ``StandardScaler`` + sklearn PCA + a fixed
``SVC(C=10, gamma='scale')``; that produced a 0.730 baseline which is not
comparable to E4's 0.629 original-image balanced accuracy.  This module wraps
the E4 code path (centred PCA, per-fold (C, g) tuning, hand-written QP SVM) so
the two follow-ups cannot drift from the primary analysis again.

All functions here are read-only with respect to the frozen artefacts: the
patient-disjoint folds are loaded from ``results/folds.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import common, pca as pcam, svm
from experiments.e4_diag import tune, _ba

PARAMS = dict(
    outer=config.OUTER_FOLDS,
    repeats=config.OUTER_REPEATS,
    inner=config.INNER_FOLDS,
    C=config.C_GRID,
    g=config.G_GRID,
)


def load_pool():
    """Return (df, img, pool, y, groups) exactly as E4 builds them."""
    df, img, _msk, splits = common.load_all()
    pool = list(splits["clf_pool"]["slice_index"])
    sub = df.set_index("index").loc[pool]
    y = sub.y.to_numpy().astype(int)
    groups = sub.pid.astype(str).to_numpy()
    return df, img, pool, y, groups


def features(images, pool):
    """64x64 area-averaged feature vectors, the E4 feature map."""
    return np.stack([common.feature(images[i]) for i in pool])


def patient_disjoint_folds():
    """The frozen E4 outer folds."""
    return json.loads((config.RESULTS_DIR / "folds.json").read_text())["folds"]


def slice_inner_folds(ytr, repeat, fold):
    """Inner folds for the slice-level control (no patient grouping)."""
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(
        n_splits=config.INNER_FOLDS,
        shuffle=True,
        random_state=config.GLOBAL_SEED + 100 * repeat + fold,
    )
    return [(a.tolist(), b.tolist()) for a, b in skf.split(np.zeros(len(ytr)), ytr)]


def fit_score(X, y, tr, te, inner, kernel="rbf"):
    """Tune and fit one E4 fold; return (balanced_accuracy, C, g, k_pca)."""
    C, g = tune(X, y, tr, inner, kernel, True, PARAMS)
    pca = pcam.PCA().fit(X[tr])
    Z = pca.transform(X[tr])
    gamma = svm.gamma_from_g(g, Z) if kernel == "rbf" else 1.0
    model = svm.SVM_QP(C=C, kernel=kernel, gamma=gamma).fit(Z, y[tr])
    dec = model.decision_function(pca.transform(X[te]))
    return _ba(y[te], np.where(dec >= 0, 1, -1)), C, g, pca.k_
