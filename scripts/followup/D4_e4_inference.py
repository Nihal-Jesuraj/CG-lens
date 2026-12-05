"""D4: chance, minimum detectable effect and TOST for the E4 primary cells.

POST HOC / EXPLORATORY.  The equivalence margin (+/-0.03 balanced accuracy),
the permutation test and the TOST analysis were fixed **after** the E4 results
were known.  Nothing in this file is pre-registered; it is a sensitivity
analysis for the paper's null claim.

The 15 fold-runs are 5-fold CV repeated 3 times, so the repeats share patients.
The standard error for paired fold differences uses the Nadeau--Bengio
correction (the same approximation as E9); it is not a substitute for
independent patients.

Chance test: two-sided permutation test of balanced accuracy against 0.5,
permuting the out-of-fold predictions within each condition/protocol.

Equivalence: TOST on the paired fold difference with margin +/-0.03 BA.

Outputs:
  results/followup/D4_e4_chance.csv
  results/followup/D4_e4_equivalence.csv
  results/followup/D4_summary.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config

PRIMARY = ["original", "M0_R4_SNR25", "M1_R4_SNR25", "M2_R4_SNR25"]


def nb_se(sd: float, n_train: float, n_test: float, J: int) -> float:
    """Nadeau--Bengio corrected standard error of the mean fold difference."""
    return float(sd * np.sqrt(1.0 / J + n_test / max(n_train, 1.0)))


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    pos, neg = y == 1, y == -1
    if not pos.any() or not neg.any():
        return float("nan")
    return 0.5 * (float(np.mean(pred[pos] == 1)) + float(np.mean(pred[neg] == -1)))


def permutation_chance(oof: pd.DataFrame, n_perm: int, seed: int) -> dict:
    """Two-sided permutation test of BA vs 0.5, permuting predictions globally."""
    y = oof.y_true.to_numpy(dtype=int)
    pred = oof.pred.to_numpy(dtype=int)
    observed = balanced_accuracy(y, pred)
    rng = np.random.default_rng(seed)
    n = len(pred)
    # One random permutation per row; vectorised over permutations.
    idx = rng.random((n_perm, n)).argsort(axis=1)
    pp = pred[idx]
    pos, neg = y == 1, y == -1
    ba = 0.5 * (np.mean(pp[:, pos] == 1, axis=1) + np.mean(pp[:, neg] == -1, axis=1))
    two_sided = float(np.mean(np.abs(ba - 0.5) >= abs(observed - 0.5)))
    return dict(
        n_oof=int(n),
        n_perm=int(n_perm),
        mean_ba=float(observed),
        p_perm_two_sided=two_sided,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=float, default=0.03, help="TOST equivalence margin in balanced accuracy")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.80)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=config.GLOBAL_SEED)
    a = ap.parse_args()

    out_dir = config.RESULTS_DIR / "followup"
    out_dir.mkdir(parents=True, exist_ok=True)

    fold = pd.read_csv(config.RESULTS_DIR / "e4_fold_metrics.csv")
    fold = fold[(fold.model == "rbf") & fold.balanced_accuracy.notna()].copy()
    oof = pd.read_csv(config.RESULTS_DIR / "e4_oof.csv")
    oof = oof[(oof.model == "rbf") & oof.condition.isin(PRIMARY)].copy()

    chance_rows = []
    for (cond, prot), g in oof.groupby(["condition", "protocol"]):
        r = permutation_chance(g, a.n_perm, a.seed)
        r.update(condition=cond, protocol=prot, analysis="permutation_vs_chance")
        chance_rows.append(r)
    chance = pd.DataFrame(chance_rows).sort_values(["protocol", "condition"])
    chance.to_csv(out_dir / "D4_e4_chance.csv", index=False)

    eq_rows = []
    for prot in ("A", "B"):
        for ca, cb in itertools.combinations(PRIMARY, 2):
            ga = fold[(fold.protocol == prot) & (fold.condition == ca)][
                ["repeat", "fold", "balanced_accuracy", "n_train", "n_test"]
            ].rename(columns={"balanced_accuracy": "ba_a"})
            gb = fold[(fold.protocol == prot) & (fold.condition == cb)][
                ["repeat", "fold", "balanced_accuracy"]
            ].rename(columns={"balanced_accuracy": "ba_b"})
            g = ga.merge(gb, on=["repeat", "fold"], how="inner")
            if len(g) < 2:
                continue
            diff = (g.ba_a - g.ba_b).to_numpy(dtype=float)
            J = len(diff)
            mean = float(np.mean(diff))
            sd = float(np.std(diff, ddof=1))
            n_train = float(g.n_train.mean())
            n_test = float(g.n_test.mean())
            se = nb_se(sd, n_train, n_test, J)
            df = J - 1
            t_crit = float(stats.t.ppf(1 - a.alpha / 2, df))
            z_power = float(stats.norm.ppf(a.power))
            mde = (t_crit + z_power) * se if se > 0 else np.nan
            lo, hi = -a.margin, a.margin
            p_lower = float(stats.t.sf((mean - lo) / se, df)) if se > 0 else np.nan
            p_upper = float(stats.t.cdf((mean - hi) / se, df)) if se > 0 else np.nan
            p_tost = max(p_lower, p_upper) if np.isfinite(p_lower) and np.isfinite(p_upper) else np.nan
            eq_rows.append(
                dict(
                    analysis="tost_paired_difference",
                    protocol=prot,
                    condition_a=ca,
                    condition_b=cb,
                    n_folds=J,
                    mean_diff=mean,
                    sd_diff=sd,
                    nb_se=se,
                    mde=mde,
                    mde_alpha=a.alpha,
                    mde_power=a.power,
                    tost_margin=a.margin,
                    p_tost=p_tost,
                    tost_equivalent=bool(np.isfinite(p_tost) and p_tost < a.alpha),
                )
            )
    eq = pd.DataFrame(eq_rows).sort_values(["protocol", "condition_a", "condition_b"])
    eq.to_csv(out_dir / "D4_e4_equivalence.csv", index=False)

    (out_dir / "D4_summary.json").write_text(
        json.dumps(
            dict(
                status="post hoc / exploratory; margin fixed after E4 results were known",
                params=vars(a),
                primary_conditions=PRIMARY,
                chance=chance.to_dict("records"),
                equivalence=eq.to_dict("records"),
            ),
            indent=1,
        )
    )
    print(chance.to_string(index=False))
    print()
    print(eq.to_string(index=False))


if __name__ == "__main__":
    main()
