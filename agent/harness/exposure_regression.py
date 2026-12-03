"""
Split each arm's return into exposure to SPY and return beyond it (paper Section 4.4).
---------------------------------------------------------------------------------------

EXPLORATORY: chosen after the gap in the share held was seen; not in the
pre-registration log.

Each run's weekly log returns over the 89 holding intervals (the opening step,
which only pays the first fee, is left out) are regressed on SPY's over the same
intervals, with an intercept:

    r_run,t = alpha + beta * r_SPY,t + e_t

SPY's series is buy-and-hold's, from evaluate.buy_and_hold, so both sides come
from the same prices. The risk-free rate is zero, as in the simulator. Standard
errors are Newey-West with a Bartlett kernel and 4 lags and no small-sample
factor; p-values are two-sided against the normal distribution.
These match statsmodels' OLS(...).fit(cov_type="HAC", cov_kwds={"maxlags": 4}).

Reported (Table 7 and the text around it):
  - the fit to the mean return of each arm's five runs: annual alpha (52 x the
    weekly intercept), its p, beta and R^2; and the same fit to the data-minus-
    control difference of the arm means
  - the appraisal ratio of each run, alpha over the standard deviation of its
    residuals, annualized with sqrt(52), averaged over the arm's runs
  - the split of the data arm's lead into beta x SPY's return and alpha x weeks
  - the share held in the fifth of the weeks with the largest absolute SPY
    return, against the other weeks

Usage (from agent/):
    python harness/exposure_regression.py --workdir workdir/rocco_2026-11-18/trading
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import buy_and_hold, discover, log_returns  # noqa: E402

WEEKS_PER_YEAR, LAGS = 52, 4
ARMS = ["control", "data", "thesis"]


def ols_hac(y: np.ndarray, x: np.ndarray, lags: int = LAGS) -> dict[str, float]:
    """OLS of y on [1, x] with Newey-West standard errors."""
    X = np.column_stack([np.ones_like(x), x])
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    coef = xtx_inv @ X.T @ y
    resid = y - X @ coef
    scores = X * resid[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        meat += weight * (gamma + gamma.T)
    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.diag(cov))
    z = coef / se
    p = [math.erfc(abs(v) / math.sqrt(2.0)) for v in z]
    r2 = 1.0 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    return {"alpha": coef[0], "beta": coef[1], "p_alpha": p[0], "r2": r2,
            "resid_sd": resid.std(ddof=k)}


def appraisal_ratio(fit: dict[str, float]) -> float:
    return fit["alpha"] / fit["resid_sd"] * math.sqrt(WEEKS_PER_YEAR)


def held_share(path: Path) -> np.ndarray:
    """Share of the portfolio in the asset over each holding interval (after the trade)."""
    rec = json.loads(path.read_text())
    position, cash = np.array(rec["position"], float), np.array(rec["cash"], float)
    price = np.array(rec["price"][:len(position)], float)
    return (position * price / (cash + position * price))[1:]


def analyse(workdir: Path) -> dict:
    runs = [r for r in discover(workdir) if r.run]
    ref = runs[0]
    spy = log_returns(ref.v0, buy_and_hold(ref.v0, ref.price, ref.cost)).iloc[1:]
    x = spy.to_numpy()
    by_arm: dict[str, list[pd.Series]] = {a: [] for a in ARMS}
    shares: dict[str, list[np.ndarray]] = {a: [] for a in ARMS}
    per_run = []
    for r in runs:
        y = log_returns(r.v0, r.value).iloc[1:]
        if not y.index.equals(spy.index):
            raise ValueError(f"{r.arm} run {r.run}: weeks do not line up with SPY")
        fit = ols_hac(y.to_numpy(), x)
        per_run.append({"arm": r.arm, "run": r.run, "p_alpha": fit["p_alpha"],
                        "appraisal": appraisal_ratio(fit)})
        by_arm[r.arm].append(y)
        shares[r.arm].append(held_share(workdir / f"{r.asset}_{r.arm}_run{r.run}" / "valid_records.json"))
    per_run = pd.DataFrame(per_run)

    means = {a: pd.concat(s, axis=1).mean(axis=1).to_numpy() for a, s in by_arm.items()}
    table = {}
    for a in ARMS:
        fit = ols_hac(means[a], x)
        table[a] = {"alpha_pct_year": 100 * WEEKS_PER_YEAR * fit["alpha"], "p": fit["p_alpha"],
                    "beta": fit["beta"], "r2": fit["r2"],
                    "appraisal_mean_of_runs": per_run.loc[per_run.arm == a, "appraisal"].mean()}
    diff = ols_hac(means["data"] - means["control"], x)
    table["data - control"] = {"alpha_pct_year": 100 * WEEKS_PER_YEAR * diff["alpha"],
                               "p": diff["p_alpha"], "beta": diff["beta"], "r2": diff["r2"]}

    gap = means["data"] - means["control"]
    big = np.abs(x) >= np.quantile(np.abs(x), 0.8)
    held = {}
    for a in ARMS:
        w = np.mean(shares[a], axis=0)
        held[a] = {"mean": 100 * w.mean(), "largest_fifth": 100 * w[big].mean(),
                   "other_weeks": 100 * w[~big].mean()}
    return {
        "weeks": len(x),
        "table": table,
        "smallest_run_p": per_run["p_alpha"].min(),
        "split_of_data_lead": {"lead_pp": 100 * gap.sum(), "spy_pct": 100 * x.sum(),
                               "beta_part_pp": 100 * diff["beta"] * x.sum(),
                               "alpha_part_pp": 100 * diff["alpha"] * len(x)},
        "share_held": held,
        "largest_fifth_weeks": int(big.sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--workdir", type=Path, required=True)
    args = ap.parse_args()
    out = analyse(args.workdir)
    print(f"{out['weeks']} holding intervals. Exploratory; not pre-registered.\n")
    print(f"{'':16}{'alpha %/yr':>11}{'p':>7}{'beta':>7}{'R2':>7}{'appraisal':>11}")
    for name, row in out["table"].items():
        ar = row.get("appraisal_mean_of_runs")
        print(f"{name:16}{row['alpha_pct_year']:+11.2f}{row['p']:7.2f}{row['beta']:7.3f}"
              f"{row['r2']:7.2f}{'' if ar is None else f'{ar:11.2f}'}")
    s = out["split_of_data_lead"]
    print(f"\nsmallest p of alpha over the 15 runs: {out['smallest_run_p']:.3f}")
    print(f"data - control lead {s['lead_pp']:.2f} pp = beta part {s['beta_part_pp']:.2f} "
          f"(SPY {s['spy_pct']:.2f}%) + alpha part {s['alpha_part_pp']:.2f}")
    print(f"\nshare held, % (largest-move fifth = {out['largest_fifth_weeks']} weeks):")
    for a, h in out["share_held"].items():
        print(f"  {a:8} mean {h['mean']:.1f}  largest fifth {h['largest_fifth']:.1f}  "
              f"other weeks {h['other_weeks']:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
