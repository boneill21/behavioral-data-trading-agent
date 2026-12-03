"""
The two charts FinAgent sends to the model, written out as text tables.

Rocco serves Qwen without its vision file, so it cannot read images. With
`chart_mode = "text"` in the configs, the two reflection stages read these
tables instead (the *_text.html templates). main.py builds both on every step;
the templates decide which one a stage sees. The charts are still drawn and
saved, for checking by eye.

Each table holds what its chart shows, computed the same way:
- Kline (low-level reflection): the bars in the environment's window, with MA5
  and the 5-week Bollinger Bands, cut at this week in evaluation exactly as
  finagent/plots/kline.py cuts the chart. Training charts show the weeks
  after this one, by FinAgent's design, and so does this table.
- Trading (high-level reflection): the same rows finagent/plots/trading.py
  plots: each past week's Adj Close, the trade it ended in, and the
  cumulative return after it, plus the target exposure behind the trade.
"""

from __future__ import annotations

import pandas as pd
import pandas_ta as ta

NO_HISTORY = "There is no trading history yet, as trading has just begun."


def _number(x) -> str:
    return "n/a" if pd.isna(x) else f"{x:.2f}"


def kline_bars(state: dict, info: dict, mode: str) -> pd.DataFrame:
    """The rows and indicators the Kline chart is drawn from."""
    # finagent/plots/interface.py::PlotsInterface.plot_kline
    price = state["price"][["open", "high", "low", "close", "volume"]].reset_index(drop=False)
    price = price.dropna(axis=0, how="any").drop_duplicates(subset=["timestamp"], keep="first")
    price = price.set_index("timestamp")
    now = pd.to_datetime(info["date"])
    now = min(price.index, key=lambda x: abs(x - now))
    # finagent/plots/kline.py::plot_kline
    if mode != "train":
        price = price[price.index <= now]
    bands = ta.bbands(price["close"], length=5)
    return price.assign(ma5=ta.sma(price["close"], length=5), bbl=bands.iloc[:, 0],
                        bbu=bands.iloc[:, 2], this_week=price.index == now)


def kline_text(state: dict, info: dict, mode: str) -> str:
    bars = kline_bars(state, info, mode)
    lines = ["Date | Open | High | Low | Close | MA5 | BBL | BBU"]
    for date, row in bars.iterrows():
        label = date.strftime("%Y-%m-%d") + (" (this week)" if row["this_week"] else "")
        lines.append(" | ".join([label] + [_number(row[c]) for c in
                                           ("open", "high", "low", "close", "ma5", "bbl", "bbu")]))
    return "\n".join(lines)


def trading_text(records: dict) -> str:
    """finagent/plots/trading.py::plot_trading's rows: it drops the latest record."""
    if len(records["date"]) < 2:
        return NO_HISTORY
    rows = zip(records["date"][:-1], records["price"][:-1], records["action"][:-1],
               records["target_exposure"][:-1], records["total_profit"][1:])
    lines = ["Date | Adj Close | Trade | Target exposure | Cumulative return after it"]
    lines += [f"{date} | {price:.2f} | {action} | {target}% | {profit:.2f}%"
              for date, price, action, target, profit in rows]
    return "\n".join(lines)
