"""
Checks of harness/chart_text.py: each table holds what its chart shows, and an
evaluation table never shows a week after this one. Offline.

Run from agent/:  .venv/bin/python harness/test_chart_text.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT))

from harness.chart_text import NO_HISTORY, kline_bars, kline_text, trading_text  # noqa: E402

DATES = pd.date_range("2025-01-03", periods=30, freq="W-FRI")
CLOSE = 500 + 10 * np.sin(np.arange(30))
PRICE = pd.DataFrame({"timestamp": DATES, "open": CLOSE - 1, "high": CLOSE + 3, "low": CLOSE - 4,
                      "close": CLOSE, "adj_close": CLOSE, "volume": 1e6}).set_index("timestamp")
NOW = {"date": "2025-03-14"}


def test_evaluation_table_stops_at_this_week():
    bars = kline_bars({"price": PRICE}, NOW, "valid")
    assert bars.index.max() == pd.Timestamp(NOW["date"])
    assert "2025-03-21" not in kline_text({"price": PRICE}, NOW, "valid")


def test_training_table_keeps_the_weeks_after_as_the_chart_does():
    assert kline_bars({"price": PRICE}, NOW, "train").index.max() == DATES[-1]


def test_this_week_is_marked_once():
    text = kline_text({"price": PRICE}, NOW, "valid")
    assert text.count("(this week)") == 1 and "2025-03-14 (this week)" in text


def test_indicators_match_their_definitions():
    bars = kline_bars({"price": PRICE}, NOW, "valid")
    close = bars["close"]
    assert np.allclose(bars["ma5"].dropna(), close.rolling(5).mean().dropna())
    sd = close.rolling(5).std()  # pandas_ta's bbands uses the sample standard deviation
    assert np.allclose(bars["bbu"].dropna(), (close.rolling(5).mean() + 2 * sd).dropna())
    assert np.allclose(bars["bbl"].dropna(), (close.rolling(5).mean() - 2 * sd).dropna())
    assert bars["ma5"].isna().sum() == 4


def test_trading_table_has_the_chart_rows():
    records = {"date": ["2025-01-03", "2025-01-10", "2025-01-17"], "price": [500.0, 510.0, 505.0],
               "action": ["BUY", "HOLD", "SELL"], "target_exposure": ["100", "100", "0"],
               "total_profit": [0.0, 1.99, 0.98]}
    lines = trading_text(records).splitlines()
    assert lines[1:] == ["2025-01-03 | 500.00 | BUY | 100% | 1.99%", "2025-01-10 | 510.00 | HOLD | 100% | 0.98%"]
    assert trading_text({k: v[:1] for k, v in records.items()}) == NO_HISTORY


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} passed")
