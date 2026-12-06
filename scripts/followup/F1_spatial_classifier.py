"""F1: spatially sensitive classifier on the E4 patient-disjoint task.

POST HOC / EXPLORATORY, NOT PRE-REGISTERED.  The design is fixed in
``scripts/followup/F1_DESIGN.md``, committed at 72be8f5 before this script was
run.  F1 asks whether the E4 null survives when the classifier is given
features that can see spatial structure: an oracle-localised ROI crop, and
HOG/LBP/first-order texture descriptors on that crop.

Everything else is the E4 pipeline: the frozen patient-disjoint folds, the E4
feature centring/PCA, the per-fold (C, g) grid, and the hand-written
class-balanced QP SVM.  Only the feature map changes.

Usage:
  python scripts/followup/F1_spatial_classifier.py --quick   # smoke test
  python scripts/followup/F1_spatial_classifier.py --n-jobs 4
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats as sps
from scipy.ndimage import gaussian_filter
from skimage.feature import hog, local_binary_pattern

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from src import common, data, pca as pcam, svm
from src import stats as st
from experiments.e4_diag import tune, run_fold, clf_metrics, soft_counts, _ba
from scripts.followup import e4_pipeline

DESIGN_COMMIT = "72be8f5e042fecc0601228e50c12cbb1cb0e5b47"
DESIGN_TIME = "2026-12-05 13:39:11 +0530"
R, SNR = config.R_PRIMARY, config.SNR_PRIMARY
PRIMARY_CONDS = ["original", f"M0_R{R}_SNR{SNR}", f"M1_R{R}_SNR{SNR}", f"M2_R{R}_SNR{SNR}"]
PRIMARY_PAIRS = [("M1", "M0"), ("M2", "M0"), ("M2", "M1")]
MARGIN = 8
N_ROI = 32
GATE_SIGNAL_MARGIN = 0.05
GATE_SHIFT_MARGIN = 0.05
E4_BASELINE = 0.629117296849971


# ------------------------------------------------------------------ ROI features
def roi_bbox(mask, margin=MARGIN):
    """Expanded ground-truth-mask bounding box, clipped to the image."""
    mask = np.asarray(mask)
    ys, xs = np.nonzero(mask > 0)
    if len(ys) == 0:
        raise ValueError("empty tumor mask")
    h, w = mask.shape
    y0 = max(int(ys.min()) - margin, 0)
    y1 = min(int(ys.max()) + 1 + margin, h)
    x0 = max(int(xs.min()) - margin, 0)
    x1 = min(int(xs.max()) + 1 + margin, w)
    return y0, y1, x0, x1


def roi_crop(img, mask, margin=MARGIN):
    y0, y1, x0, x1 = roi_bbox(mask, margin)
    return np.asarray(img)[y0:y1, x0:x1]


def feat_roi32(img, mask):
    """32x32 area-averaged crop, flattened.  1024 dimensions."""
    return data.area_resize(roi_crop(img, mask), (N_ROI, N_ROI)).ravel()


def _first_order(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    return np.array(
        [
            a.mean(),
            a.std(),
            float(sps.skew(a)),
            float(sps.kurtosis(a)),
            a.min(),
            a.max(),
            *np.percentile(a, [10, 25, 75, 90]),
        ]
    )


def feat_texture(img, mask):
    """HOG (324) + LBP histograms (28) + first-order stats (10) = 362."""
    crop = roi_crop(img, mask)
    c64 = data.area_resize(crop, (64, 64))
    h = hog(
        c64,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    # LBP is defined on integer intensities; the pipeline images are in [0, 1].
    c8 = np.clip(np.rint(c64 * 255.0), 0, 255).astype(np.uint8)
    p8 = local_binary_pattern(c8, 8, 1, method="uniform").astype(int).ravel()
    h8 = np.bincount(p8, minlength=10)[:10].astype(np.float64)
    h8 /= max(h8.sum(), 1.0)
    p16 = local_binary_pattern(c8, 16, 2, method="uniform").astype(int).ravel()
    h16 = np.bincount(p16, minlength=18)[:18].astype(np.float64)
    h16 /= max(h16.sum(), 1.0)
    c32 = data.area_resize(crop, (N_ROI, N_ROI))
    return np.concatenate([h, h8, h16, _first_order(c32)])


FEATURE_SETS = {"roi32": feat_roi32, "texture": feat_texture}


# ------------------------------------------------------------------ degradations
def degrade(img, mask, kind, param, slice_index):
    x = np.array(img, dtype=np.float64, copy=True)
    if kind == "none":
        return x
    if kind == "blur":
        return gaussian_filter(x, sigma=float(param), mode="reflect")
    if kind == "shuffle":
        y0, y1, x0, x1 = roi_bbox(mask)
        rng = np.random.default_rng(config.GLOBAL_SEED + int(slice_index))
        patch = x[y0:y1, x0:x1].ravel().copy()
        rng.shuffle(patch)
        x[y0:y1, x0:x1] = patch.reshape(y1 - y0, x1 - x0)
        return x
    raise ValueError(kind)


# ------------------------------------------------------------------ CV plumbing
def build_feature_matrix(images, pool, masks, fn):
    return np.stack([fn(images[i], masks[i]) for i in pool])


def cv_folds(folds, feats, y, pids, sidx, conds, n_jobs):
    P = e4_pipeline.PARAMS
    out = Parallel(n_jobs=n_jobs)(
        delayed(run_fold)(fo, feats, y, pids, sidx, conds, config.TUNE_WITH_SKLEARN, P, []) for fo in folds
    )
    oof = pd.DataFrame(
        [r for o in out for r in o[0]],
        columns=["repeat", "fold", "slice_index", "pid", "condition", "protocol", "model", "y_true", "decision", "margin", "pred"],
    )
    fm = pd.DataFrame([r for o in out for r in o[1]])
    return oof, fm


def condition_features(fn, images, pool, masks, conds):
    return {c: build_feature_matrix(images[c], pool, masks, fn) for c in conds}


def ba_mean(fm, cond, protocol="A", model="rbf"):
    s = fm[(fm.condition == cond) & (fm.protocol == protocol) & (fm.model == model)]
    return float(s.balanced_accuracy.mean()), float(s.balanced_accuracy.std(ddof=1))


def paired_gate_stats(oof, fm, cond_a, cond_b, protocol="A", model="rbf"):
    """Patient-clustered bootstrap CI for the BA difference (a - b)."""
    ca = soft_counts(oof, cond_a, protocol, model)
    cb = soft_counts(oof, cond_b, protocol, model)
    pids = ca.index.intersection(cb.index)
    ci = st.paired_diff_ci(ca.loc[pids].to_numpy(), cb.loc[pids].to_numpy(), "balanced_accuracy", seed_keys=(71, len(pids)))
    frac = float(np.mean(ci["dist"] < 0))
    fa = fm[(fm.condition == cond_a) & (fm.protocol == protocol) & (fm.model == model)].sort_values(["repeat", "fold"])
    fb = fm[(fm.condition == cond_b) & (fm.protocol == protocol) & (fm.model == model)].sort_values(["repeat", "fold"])
    d = fa.balanced_accuracy.to_numpy() - fb.balanced_accuracy.to_numpy()
    nb = st.nadeau_bengio_ttest(d, fa.n_train.mean(), fa.n_test.mean())
    return dict(mean_diff=float(d.mean()), ci_lo=ci["lo"], ci_hi=ci["hi"], frac_below_zero=frac, p_nb=nb["p"])


# ------------------------------------------------------------------ inference
def primary_table(oof, fm, model="rbf"):
    """All six pairs, with the three declared Protocol-A directions first.

    PRIMARY_PAIRS are the pre-declared family (Protocol A, balanced accuracy,
    Holm over three).  Every other row is exploratory.
    """
    rows = []
    names = {c: c.split("_")[0] for c in PRIMARY_CONDS}
    for protocol in ("A", "B"):
        for a, b in PRIMARY_PAIRS + [("M0", "M1"), ("M0", "original"), ("M1", "original")]:
            ca_name = "original" if a == "original" else next(c for c in PRIMARY_CONDS if names[c] == a)
            cb_name = "original" if b == "original" else next(c for c in PRIMARY_CONDS if names[c] == b)
            fa = fm[(fm.condition == ca_name) & (fm.protocol == protocol) & (fm.model == model)].sort_values(["repeat", "fold"])
            fb = fm[(fm.condition == cb_name) & (fm.protocol == protocol) & (fm.model == model)].sort_values(["repeat", "fold"])
            d = fa.balanced_accuracy.to_numpy() - fb.balanced_accuracy.to_numpy()
            nb = st.nadeau_bengio_ttest(d, fa.n_train.mean(), fa.n_test.mean())
            ca, cb = soft_counts(oof, ca_name, protocol, model), soft_counts(oof, cb_name, protocol, model)
            pids = ca.index.intersection(cb.index)
            ci = st.paired_diff_ci(ca.loc[pids].to_numpy(), cb.loc[pids].to_numpy(), "balanced_accuracy", seed_keys=(72, len(rows)))
            rows.append(
                dict(
                    feature_set=FEATURE_SET,
                    protocol=protocol,
                    metric="balanced_accuracy",
                    A=ca_name,
                    B=cb_name,
                    label=f"{a}-{b}",
                    mean_diff_folds=nb["mean"],
                    t=nb["t"],
                    df=nb["df"],
                    p_nb=nb["p"],
                    ci_lo=ci["lo"],
                    ci_hi=ci["hi"],
                    n_patients=len(pids),
                    J=len(d),
                    primary=protocol == "A" and (a, b) in PRIMARY_PAIRS,
                )
            )
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    # Declared family: the three Protocol-A pairs.
    idx = df.index[(df.protocol == "A") & df.primary]
    df.loc[idx, "p_holm"] = st.holm(df.loc[idx, "p_nb"].to_numpy())
    # Exploratory family: every Protocol-B pair.
    idxb = df.index[df.protocol == "B"]
    df.loc[idxb, "p_holm"] = st.holm(df.loc[idxb, "p_nb"].to_numpy())
    return df


def equivalence_table(fm, margin=0.03, alpha=0.05, power=0.80):
    rows = []
    for protocol in ("A", "B"):
        for a, b in itertools.combinations(PRIMARY_CONDS, 2):
            ga = fm[(fm.condition == a) & (fm.protocol == protocol) & (fm.model == "rbf")][
                ["repeat", "fold", "balanced_accuracy", "n_train", "n_test"]
            ].rename(columns={"balanced_accuracy": "ba_a"})
            gb = fm[(fm.condition == b) & (fm.protocol == protocol) & (fm.model == "rbf")][
                ["repeat", "fold", "balanced_accuracy"]
            ].rename(columns={"balanced_accuracy": "ba_b"})
            g = ga.merge(gb, on=["repeat", "fold"], how="inner")
            d = (g.ba_a - g.ba_b).to_numpy(dtype=float)
            J = len(d)
            mean, sd = float(d.mean()), float(d.std(ddof=1))
            se = float(np.sqrt((1.0 / J + g.n_test.mean() / g.n_train.mean()) * sd**2))
            df = J - 1
            t_crit = float(sps.t.ppf(1 - alpha / 2, df))
            z_power = float(sps.norm.ppf(power))
            mde = (t_crit + z_power) * se if se > 0 else np.nan
            p_lower = float(sps.t.sf((mean + margin) / se, df)) if se > 0 else np.nan
            p_upper = float(sps.t.cdf((mean - margin) / se, df)) if se > 0 else np.nan
            p_tost = max(p_lower, p_upper) if np.isfinite(p_lower) and np.isfinite(p_upper) else np.nan
            rows.append(
                dict(
                    feature_set=FEATURE_SET,
                    protocol=protocol,
                    A=a,
                    B=b,
                    mean_diff=mean,
                    nb_se=se,
                    mde=mde,
                    margin=margin,
                    p_tost=p_tost,
                    equivalent=bool(np.isfinite(p_tost) and p_tost < alpha),
                )
            )
    return pd.DataFrame(rows)


def permutation_chance(oof, n_perm, seed):
    y = oof.y_true.to_numpy(dtype=int)
    pred = oof.pred.to_numpy(dtype=int)
    observed = _ba(y, pred)
    rng = np.random.default_rng(seed)
    n = len(pred)
    idx = rng.random((n_perm, n)).argsort(axis=1)
    pp = pred[idx]
    pos, neg = y == 1, y == -1
    ba = 0.5 * (np.mean(pp[:, pos] == 1, axis=1) + np.mean(pp[:, neg] == -1, axis=1))
    p = float(np.mean(np.abs(ba - 0.5) >= abs(observed - 0.5)))
    return dict(n_oof=int(n), n_perm=int(n_perm), mean_ba=float(observed), p_perm_two_sided=p)


# ------------------------------------------------------------------ main
def main() -> None:
    global FEATURE_SET
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--n-perm", type=int, default=10000)
    a = ap.parse_args()

    out_dir = config.RESULTS_DIR / "followup"
    out_dir.mkdir(parents=True, exist_ok=True)

    df, img, msk, splits = common.load_all()
    hyper = common.load_hyper()
    pool = [int(i) for i in splits["clf_pool"]["slice_index"]]
    folds = json.loads((config.RESULTS_DIR / "folds.json").read_text())["folds"]
    if a.quick:
        folds = folds[:2]
    sub = df.set_index("index").loc[pool]
    y = sub.y.to_numpy().astype(int)
    pids = sub.pid.astype(str).to_numpy()
    sidx = np.array(pool)

    images = {"original": {i: img[i] for i in pool}}
    for m in ("M0", "M1", "M2"):
        cond = f"{m}_R{R}_SNR{SNR}"
        p = common.params_for(hyper, m, R, SNR)
        images[cond] = {i: common.reconstruct(img[i], i, m, R, SNR, p, use_cache=True)[0] for i in pool}
    images["original"] = {i: img[i] for i in pool}

    variants = [
        ("unshuffled", "none", 0),
        ("pixel_shuffle", "shuffle", 0),
        ("blur_sigma2", "blur", 2),
        ("blur_sigma4", "blur", 4),
    ]

    gate_rows, summary = [], {"status": "post hoc / exploratory", "design_commit": DESIGN_COMMIT, "design_time": DESIGN_TIME, "feature_sets": {}}

    for feat_name, fn in FEATURE_SETS.items():
        FEATURE_SET = feat_name
        print(f"=== {feat_name}: gate variants ===", flush=True)
        # Gate: original images only, degraded variants.
        gate_oof, gate_fm = [], []
        for vname, kind, param in variants:
            imgs = {i: degrade(img[i], msk[i], kind, param, i) for i in pool}
            X = np.stack([fn(imgs[i], msk[i]) for i in pool])
            oof, fm = cv_folds(folds, {"original": X}, y, pids, sidx, ["original"], a.n_jobs)
            # Rename the condition so soft_counts/BA lookups select this variant.
            oof["condition"] = vname
            fm["condition"] = vname
            gate_oof.append(oof)
            gate_fm.append(fm)
        goof = pd.concat(gate_oof, ignore_index=True)
        gfm = pd.concat(gate_fm, ignore_index=True)

        ba = {}
        for vname, _, _ in variants:
            ba[vname], sd = ba_mean(gfm, vname)
        s_shuffle = paired_gate_stats(goof, gfm, "pixel_shuffle", "unshuffled")
        s_blur2 = paired_gate_stats(goof, gfm, "blur_sigma2", "unshuffled")
        s_blur4 = paired_gate_stats(goof, gfm, "blur_sigma4", "unshuffled")
        monotone = ba["unshuffled"] > ba["blur_sigma2"] > ba["blur_sigma4"]
        blur_ok = (
            monotone
            and (
                s_blur2["ci_hi"] < 0
                or s_blur4["ci_hi"] < 0
                or (s_blur2["mean_diff"] < 0 and s_blur4["mean_diff"] < 0 and min(s_blur2["frac_below_zero"], s_blur4["frac_below_zero"]) >= 0.75)
            )
        )
        gate = {
            "feature_set": feat_name,
            "orig_ba": ba["unshuffled"],
            "pixel_shuffle_ba": ba["pixel_shuffle"],
            "blur_sigma2_ba": ba["blur_sigma2"],
            "blur_sigma4_ba": ba["blur_sigma4"],
            "gate_signal": ba["unshuffled"] >= E4_BASELINE + GATE_SIGNAL_MARGIN,
            "gate_spatial": ba["pixel_shuffle"] <= ba["unshuffled"] - GATE_SHIFT_MARGIN,
            "gate_degradation": bool(blur_ok),
            "n_folds": len(folds),
        }
        gate["pass"] = bool(gate["gate_signal"] and gate["gate_spatial"] and gate["gate_degradation"])
        gate_rows.append(dict(gate))
        gate = {
            **gate,
            "shuffle_minus_orig": s_shuffle,
            "blur2_minus_orig": s_blur2,
            "blur4_minus_orig": s_blur4,
        }
        summary["feature_sets"][feat_name] = {"gate": gate, "ran_inference": False}
        print(json.dumps({k: gate[k] for k in ("feature_set", "orig_ba", "pixel_shuffle_ba", "blur_sigma2_ba", "blur_sigma4_ba", "pass")}, indent=1), flush=True)

        # Inference: run for every feature set (the gate decides evidential weight).
        print(f"=== {feat_name}: full inference ===", flush=True)
        Xs = condition_features(fn, images, pool, msk, PRIMARY_CONDS)
        oof, fm = cv_folds(folds, Xs, y, pids, sidx, PRIMARY_CONDS, a.n_jobs)
        oof.to_csv(out_dir / f"F1_oof_{feat_name}.csv", index=False)
        fm.to_csv(out_dir / f"F1_fold_metrics_{feat_name}.csv", index=False)

        prim = primary_table(oof, fm)
        prim.to_csv(out_dir / f"F1_primary_{feat_name}.csv", index=False)
        eq = equivalence_table(fm)
        eq.to_csv(out_dir / f"F1_equivalence_{feat_name}.csv", index=False)

        chance_rows = []
        for (cond, prot), g in oof.groupby(["condition", "protocol"]):
            r = permutation_chance(g, a.n_perm, config.GLOBAL_SEED)
            r.update(feature_set=feat_name, condition=cond, protocol=prot)
            chance_rows.append(r)
        pd.DataFrame(chance_rows).to_csv(out_dir / f"F1_chance_{feat_name}.csv", index=False)

        # Headline: pre-declared Protocol A BA pairs.
        headline = prim[(prim.protocol == "A") & (prim.primary)].copy()
        summary["feature_sets"][feat_name]["ran_inference"] = True
        summary["feature_sets"][feat_name]["headline_protocolA_BA"] = headline.to_dict("records")
        m2m0 = headline[(headline.A.str.startswith("M2")) & (headline.B.str.startswith("M0"))]
        summary["feature_sets"][feat_name]["m2_minus_m0"] = m2m0.to_dict("records")[0] if len(m2m0) else None

    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(out_dir / "F1_gate.csv", index=False)

    passed = [r["feature_set"] for _, r in gate_df.iterrows() if r["pass"]]
    if passed:
        # The claim allowed by the design.
        strongest = None
        for fs in passed:
            m = summary["feature_sets"][fs].get("m2_minus_m0")
            if m and m["ci_lo"] > 0:
                strongest = fs
        if strongest:
            verdict = "reconstruction fidelity transfers once the classifier can see spatial detail"
            claim = "M2 beats M0 in Protocol A with a CI excluding zero for feature set " + strongest
        else:
            verdict = "a feature set passed the gate but the M2-M0 difference remains null"
            claim = "the null survives for a spatially sensitive feature map; report TOST and MDE"
    else:
        verdict = "no feature set passed the positive-control gate"
        claim = "the E4 null remains scoped to a global-intensity feature map and is not informative about spatial quality"

    summary["gate_passed"] = passed
    summary["verdict"] = verdict
    summary["allowed_claim"] = claim
    (out_dir / "F1_summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("VERDICT:", verdict)
    print("PASSED:", passed)


if __name__ == "__main__":
    main()
