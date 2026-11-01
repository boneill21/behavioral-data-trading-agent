"""
Write the strategy trading records FinAgent's decision prompt requires.

`finagent/prompt/helper.py::prepared_tools_params` reads an Annualized Return
Rate, Sharpe Ratio and Maximum Drawdown for four technical strategies (MACD,
KDJ & RSI, Stochastic Bollinger, Mean Reversion) plus buy-and-hold from JSON
files under `tool_params_dir`, and the run exits without them. Upstream ships
neither the files nor the code that made them.

The Appendix F decision template does not display these records (it shows
only today's signal from strategies 1, 2 and 4), so today they are required
but unseen. They are still computed from the TRAINING window only, so nothing
leaks if a template ever does show them: evaluation-window figures would tell
the agent how each strategy is about to perform.

How each record is made, mirroring the runtime as closely as possible:
  - Signal on day t: `StrategyAgents.wrapper(n, window)[-1]`, where `window` is
    the `look_back_days + 1` rows ending at t. That is the slice the agent's own
    prompt is built from (state["price"] cut at today).
  - Default parameters, no tuning. Pre-registered: tuning strategy parameters
    on returns is exactly what the protocol forbids. `best_params.json` records
    those defaults so the valid-mode lookup succeeds. (Upstream's helper.py
    then recomputes the signal with defaults anyway, line ~180.)
  - Accounting as in EnvironmentTrading.step(): BUY spends all cash on whole
    shares, SELL liquidates, both pay `transaction_cost_pct`, value is marked
    at adj_close.
  - The same bars the agent steps on: weekly (datasets/weekly/price) when the
    config sets `bar = "week"`, annualised with its `periods_per_year`.

Files written under {tool_params_dir}/{ASSET}/:
    {1..4}/exp001/default/trading_record.json   (train mode)
    {1..4}/exp001/trained/best_params.json      (valid mode)
    {1..4}/exp001/trained/best_result.json      (valid mode)
    0/exp001/default/best_result.json           (buy-and-hold, both modes)

Run from agent/:  .venv/bin/python harness/build_strategy_records.py
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from build_guidance import DEFAULT_CONFIG, config_literals

AGENT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_ROOT))
from finagent.tools import StrategyAgents  # noqa: E402

log = logging.getLogger(__name__)

STRATEGIES = {1: "strategy1_MACD", 2: "strategy2_KDJ_RSI",
              3: "strategy3_Stochastic_Bollinger", 4: "strategy4_Mean_Reversion"}


def load_prices(asset: str, weekly: bool) -> pd.DataFrame:
    folder = AGENT_ROOT / "datasets" / ("weekly" if weekly else "") / "price"
    df = pd.read_parquet(folder / f"{asset}.parquet")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.set_index("timestamp").sort_index()


def signals_for(agents: StrategyAgents, number: int, prices: pd.DataFrame,
                days: pd.DatetimeIndex, look_back: int) -> list[str]:
    out = []
    for day in days:
        end = prices.index.get_loc(day)
        window = prices.iloc[end - look_back:end + 1]
        signals, _ = agents.wrapper(number, window)
        out.append(signals[-1])
    return out


def backtest(prices: pd.Series, actions: list[str], v0: float, cost: float) -> pd.Series:
    cash, position, values = v0, 0, []
    for price, action in zip(prices, actions):
        if action == "BUY":
            n = int(np.floor(cash / price / (1 + cost)))
            cash -= n * price * (1 + cost)
            position += n
        elif action == "SELL":
            cash += position * price * (1 - cost)
            position = 0
        values.append(cash + position * price)
    return pd.Series(values, index=prices.index)


def record(values: pd.Series, v0: float, periods_per_year: int) -> dict[str, str]:
    returns = pd.concat([pd.Series([v0]), values.reset_index(drop=True)]).pct_change().dropna()
    arr = (values.iloc[-1] / v0) ** (periods_per_year / len(values)) - 1
    sd = returns.std(ddof=1)
    sr = returns.mean() / sd * math.sqrt(periods_per_year) if sd > 0 else 0.0
    peak = values.cummax().clip(lower=v0)
    mdd = ((peak - values) / peak).max()
    return {"ARR": f"{100 * arr:.2f}%", "SR": f"{sr:.2f}", "MDD": f"{100 * mdd:.2f}%"}


def write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = config_literals(args.config)
    asset, look_back = cfg["selected_asset"], cfg["look_back_days"]
    v0, cost = cfg["initial_amount"], cfg["transaction_cost_pct"]
    weekly = cfg.get("bar") == "week"
    per_year = int(cfg.get("periods_per_year", 252))
    prices = load_prices(asset, weekly)
    days = prices.loc[cfg["train_start_date"]:cfg["train_end_date"]].index
    if prices.index.get_loc(days[0]) < look_back:
        raise SystemExit("Not enough price history before train_start_date; run fetch_prices.py"
                         + (" and build_weekly.py." if weekly else "."))
    adj = prices.loc[days, "adj_close"]
    out_root = AGENT_ROOT / cfg["tool_params_dir"] / asset
    log.info("Training window %s to %s (%d %s); records -> %s", days[0].date(), days[-1].date(),
             len(days), "weekly bars" if weekly else "trading days", out_root)

    agents = StrategyAgents()
    for number, method in STRATEGIES.items():
        actions = signals_for(agents, number, prices, days, look_back)
        rec = record(backtest(adj, actions, v0, cost), v0, per_year)
        defaults = inspect.signature(getattr(agents, method)).parameters["params"].default
        base = out_root / str(number) / "exp001"
        write(base / "default" / "trading_record.json", rec)
        write(base / "trained" / "best_result.json", rec)
        write(base / "trained" / "best_params.json", defaults)
        counts = pd.Series(actions).value_counts().to_dict()
        log.info("  %d %-32s %s  signals %s", number, method, rec, counts)

    hold = ["BUY"] + ["HOLD"] * (len(days) - 1)
    rec = record(backtest(adj, hold, v0, cost), v0, per_year)
    write(out_root / "0" / "exp001" / "default" / "best_result.json", rec)
    log.info("  0 %-32s %s", "buy_and_hold", rec)


if __name__ == "__main__":
    main()
