"""
Tests for harness/evaluate.py. Run from agent/:  python harness/test_evaluate.py
(pytest-compatible, but pytest is not required.)

The core of this file is simulate(), a line-for-line replica of the accounting
in finagent/environment/trading.py::step() plus the record-keeping in
main.py::run/run_step. The alignment and buy-and-hold tests only mean
something if that replica is faithful, so keep it in step with those files.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402

COST = 1e-3
V0 = 1e4


def simulate(prices, dates, actions, v0=V0, cost=COST):
    """Replay EnvironmentTrading + main.py record-keeping.

    Returns (records dict as main.py saves it, true mark-to-market values
    after each day's trade at that day's price).
    """
    cash, position, value, price, total_profit = v0, 0, v0, prices[0], 0.0
    rec = {k: [] for k in ("value", "date", "price", "total_profit", "action", "position", "cash")}
    true_marked = []
    for t, action in enumerate(actions):
        # main.py::run_step appends the CURRENT info before deciding.
        rec["value"].append(value)
        rec["date"].append(dates[t])
        rec["price"].append(price)
        rec["total_profit"].append(total_profit)
        rec["action"].append(action)
        rec["position"].append(position)
        rec["cash"].append(cash)
        # EnvironmentTrading.step(): trade at self.price, revalue at that price...
        if action == "BUY":
            n = int(np.floor(cash / price / (1 + cost)))
            cash -= n * price * (1 + cost)
            position += n
        elif action == "SELL":
            cash += position * price * (1 - cost)
            position = 0
        value = cash + position * price
        true_marked.append(value)
        # ...then advance the day WITHOUT re-marking value.
        price = prices[t + 1]
        total_profit = 100 * (value - v0) / v0
    # main.py::run appends these once more when done.
    rec["total_profit"].append(total_profit)
    rec["date"].append(dates[len(actions)])
    rec["price"].append(prices[len(actions)])
    return rec, np.array(true_marked)


def market(n=260, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-05-01", periods=n + 1)
    prices = 500 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n + 1)))
    return list(prices), [d.strftime("%Y-%m-%d") for d in dates]


def write_run(root: Path, tag: str, rec: dict, cost=COST):
    d = root / tag
    d.mkdir(parents=True)
    (d / "valid_records.json").write_text(json.dumps(rec))
    (d / "config.py").write_text(f"selected_asset = 'SPY'\ntransaction_cost_pct = {cost}\n")


def test_realignment_recovers_true_marked_values():
    prices, dates = market()
    rng = np.random.default_rng(1)
    actions = list(rng.choice(["BUY", "HOLD", "SELL"], size=len(prices) - 1))
    rec, true_marked = simulate(prices, dates, actions)
    with tempfile.TemporaryDirectory() as tmp:
        write_run(Path(tmp), "SPY_control_run1", rec)
        v0, value, price = ev.load_run(Path(tmp) / "SPY_control_run1" / "valid_records.json")
    assert v0 == V0
    assert np.allclose(value.to_numpy(), true_marked, rtol=0, atol=1e-9)
    assert np.allclose(price.to_numpy(), prices[:-1])
    # And the naive reading really is wrong: value[i] beside date[i] is a day stale.
    assert not np.allclose(rec["value"][1:], true_marked[1:])


def test_buy_and_hold_equals_env_buying_on_day_one():
    prices, dates = market()
    actions = ["BUY"] + ["HOLD"] * (len(prices) - 2)
    rec, _ = simulate(prices, dates, actions)
    with tempfile.TemporaryDirectory() as tmp:
        write_run(Path(tmp), "SPY_control_run1", rec)
        v0, value, price = ev.load_run(Path(tmp) / "SPY_control_run1" / "valid_records.json")
    bh = ev.buy_and_hold(v0, price, COST)
    assert np.allclose(bh.to_numpy(), value.to_numpy(), rtol=0, atol=1e-9)


def test_metrics_by_hand():
    idx = pd.to_datetime(["2024-05-01", "2024-05-02"])
    m = ev.metrics(100.0, pd.Series([110.0, 99.0], index=idx))
    r = np.array([math.log(1.1), math.log(0.9)])
    assert math.isclose(m["CR"], 100 * math.log(0.99))
    assert math.isclose(m["AV"], 100 * r.std(ddof=1) * math.sqrt(252))
    assert math.isclose(m["SR"], r.mean() / r.std(ddof=1) * math.sqrt(252))
    assert math.isclose(m["MDD"], 100 * (110 - 99) / 110)
    flat = ev.metrics(100.0, pd.Series([100.0, 100.0], index=idx))
    assert math.isnan(flat["SR"]) and flat["CR"] == 0 and flat["MDD"] == 0


def test_weekly_runs_annualise_with_52_steps():
    idx = pd.date_range("2024-01-05", periods=4, freq="W-FRI")
    value = pd.Series([101.0, 99.0, 103.0, 104.0], index=idx)
    daily, weekly = ev.metrics(100.0, value), ev.metrics(100.0, value, periods_per_year=52)
    assert abs(weekly["CR"] - daily["CR"]) < 1e-12           # CR does not annualise
    assert abs(weekly["SR"] / daily["SR"] - math.sqrt(52 / 252)) < 1e-12
    assert abs(weekly["AV"] / daily["AV"] - math.sqrt(52 / 252)) < 1e-12
    prices, dates = market()
    rec, _ = simulate(prices, dates, ["BUY"] + ["HOLD"] * (len(prices) - 2))
    with tempfile.TemporaryDirectory() as tmp:
        write_run(Path(tmp), "SPY_control_run1", rec)
        with open(Path(tmp) / "SPY_control_run1" / "config.py", "a") as f:
            f.write("periods_per_year = 52\n")
        assert ev.discover(Path(tmp))[0].periods_per_year == 52


def test_median_run_rule():
    same = pd.DataFrame({"CR": [1, 2, 3, 4, 5], "SR": [1, 2, 3, 4, 5],
                         "AV": [5, 4, 3, 2, 1], "MDD": [2, 1, 3, 5, 4]},
                        index=[1, 2, 3, 4, 5])
    assert ev.median_run(same) == (3, "all four medians in one run")
    split = same.assign(CR=[3, 1, 2, 4, 5])   # median CR now in run 1
    chosen, rule = ev.median_run(split)
    assert chosen == 3 and rule.startswith("medians split")


def test_contrast_detects_a_real_difference_and_not_a_fake_one():
    rng = np.random.default_rng(7)
    weeks = 120
    common = rng.normal(0.002, 0.02, weeks)           # shared market path
    runs = lambda shift: np.vstack([common + shift + rng.normal(0, 0.003, weeks)
                                    for _ in range(5)])
    control, better = runs(0.0), runs(0.004)          # +0.4% per week
    res = ev.contrast(better, control, 2000, 4, np.random.default_rng(1))
    assert res["ci_low"] > 0 and res["p"] < 0.01
    assert math.isclose(res["delta_CR"], 100 * (better.mean(0) - control.mean(0)).sum())
    null = ev.contrast(control, control.copy(), 2000, 4, np.random.default_rng(1))
    assert null["delta_CR"] == 0 and null["ci_low"] < 0 < null["ci_high"]


def test_end_to_end_report():
    prices, dates = market()
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "trading"
        for arm in ("control", "data", "thesis"):
            for k in range(1, 6):
                actions = list(rng.choice(["BUY", "HOLD", "SELL"], size=len(prices) - 1,
                                          p=[0.1, 0.8, 0.1]))
                rec, _ = simulate(prices, dates, actions)
                write_run(root, f"SPY_{arm}_run{k}", rec)
        report = ev.evaluate(root, ev.DEFAULT_CONTRASTS, 0.0, 500, 4, 0, COST)
        assert "| data − control | PRIMARY |" in report
        assert "| thesis − data | secondary |" in report
        assert "## Position sizing" in report
        assert "read from the runs' dumped config.py" in report
        assert (Path(tmp) / "evaluation" / "report.md").exists()
        per_run = pd.read_csv(Path(tmp) / "evaluation" / "per_run_metrics.csv")
        assert len(per_run) == 15


def test_position_stats():
    prices, dates = market(n=52)
    rec, _ = simulate(prices, dates, ["BUY"] + ["HOLD"] * 51, v0=1e6)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "records.json"
        path.write_text(json.dumps(rec))
        stats = ev.position_stats(path, 52)
    assert stats["exposure"] > 99
    assert 0.7 < stats["turnover"] < 1.2, stats  # one purchase of the whole portfolio in one year


def test_identical_repeats_are_flagged():
    prices, dates = market()
    rec, _ = simulate(prices, dates, ["BUY"] + ["HOLD"] * (len(prices) - 2))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "trading"
        for k in range(1, 4):
            write_run(root, f"SPY_control_run{k}", rec)
        report = ev.evaluate(root, ev.DEFAULT_CONTRASTS, 0.0, 100, 4, 0, COST)
    assert "only 1 distinct value path" in report


def test_mismatched_windows_are_refused():
    prices, dates = market()
    rec_a, _ = simulate(prices, dates, ["HOLD"] * (len(prices) - 1))
    rec_b, _ = simulate(prices[1:], dates[1:], ["HOLD"] * (len(prices) - 2))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "trading"
        write_run(root, "SPY_control_run1", rec_a)
        write_run(root, "SPY_data_run1", rec_b)
        try:
            ev.evaluate(root, ev.DEFAULT_CONTRASTS, 0.0, 100, 4, 0, COST)
        except SystemExit as e:
            assert "different dates" in str(e)
        else:
            raise AssertionError("mismatched windows were not refused")


def test_unfinished_run_is_refused():
    prices, dates = market()
    rec, _ = simulate(prices, dates, ["HOLD"] * (len(prices) - 1))
    rec["date"].pop(); rec["price"].pop(); rec["total_profit"].pop()
    with tempfile.TemporaryDirectory() as tmp:
        write_run(Path(tmp), "SPY_control_run1", rec)
        try:
            ev.load_run(Path(tmp) / "SPY_control_run1" / "valid_records.json")
        except ValueError as e:
            assert "did not finish" in str(e)
        else:
            raise AssertionError("unfinished run was accepted")


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001 — report every failure, then exit non-zero
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
