"""
Checks of the position sizing in harness/target_exposure.py, on the real
environment class with its data stubbed out. Offline.

Run from agent/:  .venv/bin/python harness/test_target_exposure.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT))

from finagent.environment.trading import EnvironmentTrading  # noqa: E402
from harness.target_exposure import (ACTION_MAP, current_exposure, install, parse_target,  # noqa: E402
                                     shares_to_trade)

install()
COST = 1e-4
V0 = 1e6


class Env(EnvironmentTrading):
    """The real step, buy and sell over a fixed price list."""

    def __init__(self, prices):
        self.prices_df = pd.DataFrame({"adj_close": prices}, index=pd.date_range("2025-01-03", periods=len(prices), freq="W-FRI"))
        self.action_map, self.target_exposure = ACTION_MAP, 0
        self.transaction_cost_pct, self.action_radius, self.symbol = COST, 1, "SPY"
        self.asset_type, self.initial_amount = "etf", V0
        self.day, self.end_day = 0, len(prices) - 1
        self.cash, self.value, self.position, self.ret = V0, V0, 0, 0
        self.discount, self.total_return, self.total_profit, self.action = 1.0, 0, 0, "HOLD"
        self.date, self.price = self.get_current_date(), self.get_current_price()

    def get_state(self):
        return {}

    def current_value(self, price):
        return self.cash + self.position * price


def test_answers():
    assert parse_target("50") == "50" and parse_target(" 75% ") == "75" and parse_target("0") == "0"
    for bad in ("BUY", "60", "", "100.0", "-25"):
        try:
            parse_target(bad)
        except KeyError:
            continue
        raise AssertionError(f"{bad!r} was accepted")


def test_100_from_flat_buys_what_upstream_buy_bought():
    env = Env([500.0, 510.0, 520.0])
    _, _, _, _, info = env.step(100)
    assert info["position"] == int(V0 / 500.0 / (1 + COST))
    assert info["action"] == "BUY" and info["target_exposure"] == 100
    assert 0 <= info["cash"] < 500.0 * (1 + COST)


def test_0_sells_everything_and_pays_the_cost():
    env = Env([500.0, 500.0, 500.0])
    env.step(100)
    shares = env.position
    cash = env.cash
    _, _, _, _, info = env.step(0)
    assert info["position"] == 0 and info["action"] == "SELL"
    assert info["cash"] == cash + shares * 500.0 * (1 - COST)


def test_targets_reach_their_share_of_the_portfolio():
    env = Env([500.0] * 6)
    for target in (25, 75, 50, 100, 25):
        _, _, _, _, info = env.step(target)
        assert abs(current_exposure(info) - target) < 0.1, (target, current_exposure(info))


def test_repeating_a_target_never_trades_though_the_price_drifts():
    env = Env([500.0, 800.0, 200.0, 500.0])
    env.step(50)
    shares = env.position
    for _ in range(2):
        _, _, _, _, info = env.step(50)
        assert info["position"] == shares and info["action"] == "HOLD"


def test_a_new_target_rebalances_from_the_drifted_position():
    env = Env([500.0, 1000.0, 1000.0])
    env.step(50)
    _, _, _, _, info = env.step(25)
    assert info["action"] == "SELL"
    assert abs(current_exposure(info) - 25) < 0.1


def test_cash_never_goes_negative_and_position_stays_whole():
    env = Env([500.0, 480.0, 530.0, 450.0, 610.0, 590.0, 400.0])
    for target in (100, 75, 100, 25, 100, 0):
        _, _, _, _, info = env.step(target)
        assert info["cash"] >= 0 and info["position"] >= 0 and int(info["position"]) == info["position"]


def test_shares_to_trade_is_signed():
    assert shares_to_trade(100, 0, 1000.0, 100.0, 0.0) == 10
    assert shares_to_trade(0, 10, 0.0, 100.0, 0.0) == -10
    assert shares_to_trade(50, 10, 0.0, 100.0, 0.0) == -5


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} passed")
