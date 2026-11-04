"""
Score FinAgent runs with the INVESTORBENCH evaluation protocol.
---------------------------------------------------------------

Protocol source: Li et al. (2025), "INVESTORBENCH: A Benchmark for Financial
Decision-Making Tasks with LLM-based Agents", ACL 2025. Adopted as written:

  METRICS (their Appendix B; CR and SR are primary, their Section 3.3)
    CR   Cumulative Return, %      100 * sum_t r_t
    SR   Sharpe Ratio              (mean(r) - r_f) / std(r) * sqrt(P)
    AV   Annualized Volatility, %  100 * std(r) * sqrt(P)
    MDD  Maximum Drawdown, %       100 * max_t (peak_t - V_t) / peak_t
    where r_t is the LOG return over one agent step and P the steps per year:
    252 for the paper's daily steps, 52 for this study's weekly ones (read
    from `periods_per_year` in each run's dumped config.py; 252 if absent).

  REPETITION (their Section 4.1)
    Each arm is run several times (five in the paper). The reported trajectory
    is the run holding the median of CR, SR, AV and MDD, or, if those medians
    fall in different runs, the run holding the median SR.

  BASELINE
    Buy-and-hold on the same asset over the same window.

THREE DELIBERATE DEPARTURES

  1. r_t is the log return of the PORTFOLIO VALUE, not their Eq. 8's
     ln(p_{t+1}/p_t) * action_t. Eq. 8 is frictionless. The value FinAgent
     records already has the transaction cost taken out, so this is Eq. 8 made
     net of costs, which the study's primary outcome requires. For a
     frictionless all-in long/flat agent the two coincide.

  2. SR is the standard annualised Sharpe with r_f stated (default 0). The
     paper does not give r_f or an annualisation convention, and its reported
     values are exactly 0.48x the standard annualised Sharpe implied by its own
     CR and AV (Table 2, buy-and-hold rows for MSFT, JNJ, UVV and HON alike).
     SR values from this module are therefore NOT numerically comparable with
     the paper's tables. Compare arms with each other, not with InvestorBench.

  3. Inference is added. The paper reports one trajectory per model: it
     describes, it does not test. This study asks whether arms differ, so each
     contrast gets a confidence interval from a two-level bootstrap:
     runs are resampled within each arm (run-to-run LLM noise), then weeks are
     resampled in circular blocks (serial dependence in returns). The contrast
     is on CR, because CR_X - CR_Y = sum_t (r_X,t - r_Y,t): testing the mean
     return difference IS testing the CR difference, and it is also the
     abstract's primary outcome (difference in mean weekly net return).

RECORD ALIGNMENT (read before changing load_run)

  finagent/environment/trading.py::step() executes today's trade at today's
  price, stores the post-trade value, and only then advances the date. So in
  valid_records.json, value[i] sits beside date[i] but is marked at
  price[i-1]. Read naively, every agent return lands one day later than the
  buy-and-hold return computed from the same prices. load_run() realigns:
  the value marked at date[t] is value[t+1], and the final one is recovered
  from total_profit[-1], which main.py appends once more when the run ends.
  test_evaluate.py proves the realignment against a replica of step().

RUN LAYOUT

  <workdir>/<ASSET>_<arm>_run<k>/valid_records.json
  <workdir>/<ASSET>_<arm>_run<k>/config.py        (dumped by main.py)

  which is what main.py writes when a config's tag is f"{asset}_{arm}_run{k}"
  and workdir is "workdir/trading".

Usage (from agent/):
    python harness/evaluate.py
    python harness/evaluate.py --contrast data:control --contrast thesis:data
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

AGENT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKDIR = AGENT_ROOT / "workdir" / "trading"

METRICS = ("CR", "SR", "AV", "MDD")
TRADING_DAYS = 252          # steps per year when a run's config does not say
PERIODS_LINE = re.compile(r"^periods_per_year\s*=\s*(\d+)\s*$", re.MULTILINE)
RUN_DIR = re.compile(r"^(?P<asset>[A-Za-z0-9.^-]+)_(?P<arm>[A-Za-z0-9]+)_run(?P<run>\d+)$")
COST_LINE = re.compile(r"^transaction_cost_pct\s*=\s*([0-9.eE+-]+)\s*$", re.MULTILINE)

# First contrast present in the data is reported as PRIMARY. The order encodes
# the pre-registered hierarchy: data vs control answers the abstract's
# question; the thesis contrasts are secondary.
DEFAULT_CONTRASTS = (("data", "control"), ("thesis", "data"), ("thesis", "control"))


@dataclass
class Run:
    asset: str
    arm: str
    run: int
    v0: float
    value: pd.Series      # mark-to-market value after each step's trade, by date
    price: pd.Series      # the adj_close the environment traded at, by date
    cost: float | None    # transaction_cost_pct from the run's dumped config
    periods_per_year: int = TRADING_DAYS  # 52 for weekly steps
    exposure: float = float("nan")  # average percent of the portfolio in the asset
    turnover: float = float("nan")  # value traded per year, as a multiple of portfolio value


def load_run(path: Path) -> tuple[float, pd.Series, pd.Series]:
    """Return (initial value, realigned value path, traded prices)."""
    rec = json.loads(path.read_text())
    values, dates, prices, profit = rec["value"], rec["date"], rec["price"], rec["total_profit"]
    n = len(values)
    if n < 2:
        raise ValueError(f"{path}: fewer than two trading steps recorded")
    if len(dates) != n + 1 or len(prices) != n + 1:
        raise ValueError(
            f"{path}: {n} steps but {len(dates)} dates — the run did not finish "
            "(main.py appends a final date/price/total_profit only on `done`)")
    v0 = float(values[0])
    final = v0 * (1.0 + float(profit[-1]) / 100.0)
    index = pd.DatetimeIndex(pd.to_datetime(dates[:n]), name="date")
    marked = pd.Series([*map(float, values[1:]), final], index=index)
    traded_at = pd.Series(list(map(float, prices[:n])), index=index)
    return v0, marked, traded_at


def position_stats(path: Path, periods_per_year: int) -> dict[str, float]:
    """Average exposure and yearly turnover, which describe sizing and do not rank runs.

    Each record is the state before that step's decision, so the first is always
    flat and is left out of the average. A trade shows as the change in position
    between two records, at the first one's price. The last decision's trade has
    no record after it and is not counted. Turnover is the value traded, buys and
    sells together, as a multiple of the average portfolio value.
    """
    rec = json.loads(path.read_text())
    position, cash = np.array(rec["position"], float), np.array(rec["cash"], float)
    price = np.array(rec["price"][:len(position)], float)
    value = cash + position * price
    traded = np.abs(np.diff(position)) * price[:-1]
    return {"exposure": 100.0 * float((position * price / value)[1:].mean()),
            "turnover": float(traded.sum() / value.mean() * periods_per_year / len(traded))}


def log_returns(v0: float, value: pd.Series) -> pd.Series:
    path = np.concatenate([[v0], value.to_numpy()])
    return pd.Series(np.diff(np.log(path)), index=value.index)


def metrics(v0: float, value: pd.Series, rf: float = 0.0,
            periods_per_year: int = TRADING_DAYS) -> dict[str, float]:
    path = np.concatenate([[v0], value.to_numpy()])
    r = np.diff(np.log(path))
    sd = r.std(ddof=1)
    rf_step = math.log1p(rf) / periods_per_year
    peak = np.maximum.accumulate(path)
    return {
        "CR": 100.0 * r.sum(),
        # An arm that never leaves cash has zero volatility; Sharpe is undefined.
        "SR": (r.mean() - rf_step) / sd * math.sqrt(periods_per_year) if sd > 0 else float("nan"),
        "AV": 100.0 * sd * math.sqrt(periods_per_year),
        "MDD": 100.0 * float(((peak - path) / peak).max()),
    }


def buy_and_hold(v0: float, price: pd.Series, cost: float) -> pd.Series:
    """Buy on day one at the environment's own sizing rule, then hold.

    Mirrors EnvironmentTrading.eval_buy_position/buy exactly, so the baseline
    pays the same cost and holds the same whole-share position an agent would
    if it answered a target of 100 on the first day and repeated it thereafter.
    """
    p0 = float(price.iloc[0])
    shares = int(np.floor(v0 / p0 / (1.0 + cost)))
    cash = v0 - shares * p0 * (1.0 + cost)
    return cash + shares * price


def median_run(table: pd.DataFrame) -> tuple[int, str]:
    """InvestorBench's reported-trajectory rule over rows=runs, cols=METRICS."""
    middle = (len(table) - 1) // 2
    picks = {m: table[m].sort_values(kind="stable").index[middle] for m in METRICS}
    note = "" if len(table) % 2 else f" (even run count {len(table)}: lower-middle used)"
    if len(set(picks.values())) == 1:
        return int(picks["SR"]), "all four medians in one run" + note
    return int(picks["SR"]), "medians split across runs; median-SR run" + note


def weekly(r: pd.Series) -> pd.Series:
    return r.groupby(r.index.to_period("W-FRI")).sum()


def _block_index(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    starts = rng.integers(0, n, math.ceil(n / block))
    return ((starts[:, None] + np.arange(block)) % n).ravel()[:n]


def contrast(wx: np.ndarray, wy: np.ndarray, n_boot: int, block: int,
             rng: np.random.Generator) -> dict[str, float]:
    """Difference in CR (percentage points over the window), X minus Y.

    wx, wy: (runs, weeks) weekly log returns, weeks aligned. Point estimate uses
    every run; the bootstrap resamples runs within each arm, then week-blocks.
    """
    weeks = wx.shape[1]
    delta = 100.0 * (wx.mean(axis=0) - wy.mean(axis=0)).sum()
    boot = np.empty(n_boot)
    for b in range(n_boot):
        d = (wx[rng.integers(0, len(wx), len(wx))].mean(axis=0)
             - wy[rng.integers(0, len(wy), len(wy))].mean(axis=0))
        boot[b] = 100.0 * d[_block_index(weeks, block, rng)].sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = min(1.0, 2.0 * min((boot <= 0).mean(), (boot >= 0).mean()))
    return {"delta_CR": delta, "ci_low": lo, "ci_high": hi, "p": p, "weeks": weeks}


def discover(workdir: Path) -> list[Run]:
    runs = []
    for d in sorted(p for p in workdir.iterdir() if p.is_dir()):
        m = RUN_DIR.match(d.name)
        records = d / "valid_records.json"
        if not m or not records.exists():
            continue
        v0, value, price = load_run(records)
        cfg = d / "config.py"
        text = cfg.read_text() if cfg.exists() else ""
        found, periods = COST_LINE.search(text), PERIODS_LINE.search(text)
        per_year = int(periods.group(1)) if periods else TRADING_DAYS
        runs.append(Run(m["asset"], m["arm"].lower(), int(m["run"]), v0, value, price,
                        float(found.group(1)) if found else None, per_year,
                        **position_stats(records, per_year)))
    return runs


def _check_comparable(runs: list[Run]) -> None:
    ref = runs[0]
    for r in runs[1:]:
        where = f"{r.asset}_{r.arm}_run{r.run} vs {ref.asset}_{ref.arm}_run{ref.run}"
        if r.asset != ref.asset:
            raise SystemExit(f"FAIL: mixed assets ({where})")
        if not r.value.index.equals(ref.value.index):
            raise SystemExit(f"FAIL: runs cover different dates ({where})")
        if not np.allclose(r.price.to_numpy(), ref.price.to_numpy()):
            raise SystemExit(f"FAIL: runs traded at different prices ({where})")
        if r.v0 != ref.v0:
            raise SystemExit(f"FAIL: different initial amounts ({where})")
        if r.periods_per_year != ref.periods_per_year:
            raise SystemExit(f"FAIL: runs step at different frequencies ({where})")
    costs = {r.cost for r in runs if r.cost is not None}
    if len(costs) > 1:
        raise SystemExit(f"FAIL: runs used different transaction costs: {sorted(costs)}")


def _fmt(x: float, digits: int = 3) -> str:
    return "n/a" if x != x else f"{x:.{digits}f}"


def evaluate(workdir: Path, contrasts, rf: float, n_boot: int, block: int,
             seed: int, default_cost: float) -> str:
    runs = discover(workdir)
    if not runs:
        raise SystemExit(f"No finished runs matching <ASSET>_<arm>_run<k>/ under {workdir}")
    _check_comparable(runs)

    ref = runs[0]
    found = [r.cost for r in runs if r.cost is not None]
    cost = found[0] if found else default_cost
    cost_note = ("read from the runs' dumped config.py" if found
                 else f"NOT found in any config.py; --cost {default_cost} assumed")

    per_year = ref.periods_per_year
    step = {52: "weekly", 252: "daily"}.get(per_year, f"1/{per_year}-year")
    rows = [{"arm": r.arm, "run": r.run, **metrics(r.v0, r.value, rf, per_year),
             "exposure": r.exposure, "turnover": r.turnover} for r in runs]
    per_run = pd.DataFrame(rows).sort_values(["arm", "run"]).reset_index(drop=True)
    bh = metrics(ref.v0, buy_and_hold(ref.v0, ref.price, cost), rf, per_year)

    lines = [
        "# InvestorBench-protocol evaluation", "",
        f"- Asset: **{ref.asset}**   Window: {ref.value.index[0].date()} to "
        f"{ref.value.index[-1].date()} ({len(ref.value)} {step} steps; annualised with {per_year})",
        f"- Transaction cost: {cost:g} ({cost_note})   Risk-free rate: {rf:g} annual",
        f"- Returns are {step} log returns of portfolio value, net of transaction costs.",
        "- SR is the standard annualised Sharpe and is not comparable with "
        "InvestorBench's published values (see module docstring).", "",
        "## Reported trajectory per arm (median-run rule)", "",
        "| arm | runs | CR % | SR | AV % | MDD % | selected | rule |",
        "|---|---|---|---|---|---|---|---|",
        f"| buy-and-hold | 1 | {_fmt(bh['CR'])} | {_fmt(bh['SR'])} | {_fmt(bh['AV'])} "
        f"| {_fmt(bh['MDD'])} | — | deterministic |",
    ]
    for arm, t in per_run.groupby("arm", sort=True):
        table = t.set_index("run")[list(METRICS)]
        chosen, rule = median_run(table)
        c = table.loc[chosen]
        lines.append(f"| {arm} | {len(table)} | {_fmt(c.CR)} | {_fmt(c.SR)} | {_fmt(c.AV)} "
                     f"| {_fmt(c.MDD)} | run{chosen} | {rule} |")

    lines += ["", "## Run-to-run spread (min / median / max)", "",
              "| arm | CR % | SR | AV % | MDD % |", "|---|---|---|---|---|"]
    for arm, t in per_run.groupby("arm", sort=True):
        cells = [f"{_fmt(t[m].min(), 2)} / {_fmt(t[m].median(), 2)} / {_fmt(t[m].max(), 2)}"
                 for m in METRICS]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")

    lines += ["", "## Position sizing, across runs (min / median / max)", "",
              "Buy-and-hold is about 100% exposed and trades once.", "",
              "| arm | average exposure % | turnover per year (x portfolio) |", "|---|---|---|"]
    for arm, t in per_run.groupby("arm", sort=True):
        cells = [f"{_fmt(t[m].min(), 2)} / {_fmt(t[m].median(), 2)} / {_fmt(t[m].max(), 2)}"
                 for m in ("exposure", "turnover")]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")

    arms = set(per_run["arm"])
    present = [(x, y) for x, y in contrasts if x in arms and y in arms]
    missing = [(x, y) for x, y in contrasts if (x, y) not in present]
    rng = np.random.default_rng(seed)
    weekly_by_arm = {
        arm: np.vstack([weekly(log_returns(r.v0, r.value)).to_numpy()
                        for r in runs if r.arm == arm])
        for arm in arms
    }
    contrast_rows = []
    lines += ["", "## Contrasts (difference in CR, percentage points over the window)", "",
              f"Two-level bootstrap: runs resampled within arm, then {block}-week circular "
              f"blocks; {n_boot} draws; seed {seed}. Percentile 95% CI; two-sided p.", "",
              "| contrast | role | ΔCR pp | 95% CI | p | runs (X, Y) |",
              "|---|---|---|---|---|---|"]
    for i, (x, y) in enumerate(present):
        res = contrast(weekly_by_arm[x], weekly_by_arm[y], n_boot, block, rng)
        role = "PRIMARY" if i == 0 else "secondary"
        contrast_rows.append({"contrast": f"{x} - {y}", "role": role, **res})
        lines.append(f"| {x} − {y} | {role} | {res['delta_CR']:+.2f} | "
                     f"[{res['ci_low']:+.2f}, {res['ci_high']:+.2f}] | {res['p']:.3f} | "
                     f"{len(weekly_by_arm[x])}, {len(weekly_by_arm[y])} |")
    if not present:
        lines.append("| (none — fewer than two of the named arms have finished runs) | | | | | |")
    for x, y in missing:
        lines.append(f"\n_Skipped {x} − {y}: arm(s) with no finished runs._")
    # finagent/provider/provider.py defaults every call to seed=42. If repeats
    # were launched without varying it, "five runs" can be one run five times,
    # and the bootstrap would then treat LLM variability as zero.
    for arm in sorted(arms):
        paths = {tuple(np.round(r.value.to_numpy(), 6)) for r in runs if r.arm == arm}
        n_runs = sum(r.arm == arm for r in runs)
        if n_runs > 1 and len(paths) < n_runs:
            lines.append(f"\n_Warning: arm {arm} has {n_runs} runs but only {len(paths)} "
                         "distinct value path(s). Check that each repeat used its own seed._")
    small = sorted(a for a in arms if len(weekly_by_arm[a]) < 3)
    if small:
        lines.append(f"\n_Warning: arm(s) {', '.join(small)} have fewer than 3 runs; "
                     "run-level resampling cannot represent LLM variability._")

    out = workdir.parent / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(out / "per_run_metrics.csv", index=False)
    pd.DataFrame(contrast_rows).to_csv(out / "contrasts.csv", index=False)
    report = "\n".join(lines) + "\n"
    (out / "report.md").write_text(report)
    return report


def _parse_contrast(text: str) -> tuple[str, str]:
    x, sep, y = text.partition(":")
    if not sep or not x or not y:
        raise argparse.ArgumentTypeError(f"expected X:Y, got {text!r}")
    return x.lower(), y.lower()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="InvestorBench-protocol scoring of FinAgent runs.")
    p.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    p.add_argument("--contrast", type=_parse_contrast, action="append",
                   help="X:Y, repeatable; the first given is PRIMARY. "
                        "Default: data:control, thesis:data, thesis:control")
    p.add_argument("--rf", type=float, default=0.0, help="annual risk-free rate for SR")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--block", type=int, default=4, help="bootstrap block length, weeks")
    p.add_argument("--seed", type=int, default=20260924)
    p.add_argument("--cost", type=float, default=1e-4,
                   help="transaction cost used for buy-and-hold only if no run config states it")
    args = p.parse_args(argv)
    report = evaluate(args.workdir, args.contrast or DEFAULT_CONTRASTS, args.rf,
                      args.n_boot, args.block, args.seed, args.cost)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
