"""
Download the daily price file FinAgent reads: agent/datasets/price/{ASSET}.parquet.

Both arms read this file identically. Columns match finagent/data/dataset.py:
timestamp, open, high, low, close, adj_close, volume.

The range is taken from the experiment config: from well before
train_start_date (the environment looks back `look_back_days` trading days, and
the Kline chart needs a window) to the last available day. Prices after
valid_end_date are kept deliberately: training-mode reflection needs
long_term_next_date_range steps of hindsight at the end of the training window,
and evaluation-mode templates never see *_next_* values (Stage 0 enforces that).

The file is always daily. With `bar = "week"` in the config, harness/build_weekly.py
then makes the weekly bars the agent reads, and checks it has look_back_days
weekly bars before training starts.

Run from agent/:  .venv/bin/python harness/fetch_prices.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from build_guidance import DEFAULT_CONFIG, config_literals

log = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "datasets" / "price"

# Calendar days fetched before train_start_date: ~60 trading days for a daily
# config; for a weekly one, look_back_days weeks plus a few spare.
LEAD_DAYS = 90


def lead_days(cfg: dict) -> int:
    if cfg.get("bar") == "week":
        return max(LEAD_DAYS, (int(cfg["look_back_days"]) + 6) * 7)
    return LEAD_DAYS


def fetch(asset: str, start: str) -> pd.DataFrame:
    raw = yf.Ticker(asset).history(start=start, auto_adjust=False, actions=False)
    if raw.empty:
        raise SystemExit(f"yfinance returned no rows for {asset} from {start}.")
    frame = pd.DataFrame({
        "timestamp": raw.index.tz_localize(None).normalize(),
        "open": raw["Open"].to_numpy(),
        "high": raw["High"].to_numpy(),
        "low": raw["Low"].to_numpy(),
        "close": raw["Close"].to_numpy(),
        "adj_close": raw["Adj Close"].to_numpy(),
        "volume": raw["Volume"].to_numpy(),
    })
    return frame.dropna().sort_values("timestamp").reset_index(drop=True)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = config_literals(args.config)
    asset = cfg["selected_asset"]
    start = (pd.Timestamp(cfg["train_start_date"]) - pd.Timedelta(days=lead_days(cfg))).strftime("%Y-%m-%d")
    frame = fetch(asset, start)

    before = (frame["timestamp"] < cfg["train_start_date"]).sum()
    if cfg.get("bar") != "week" and before < cfg["look_back_days"]:
        raise SystemExit(f"Only {before} trading days before train_start_date; "
                         f"the environment needs {cfg['look_back_days']}.")
    last = frame["timestamp"].max()
    if last < pd.Timestamp(cfg["valid_end_date"]):
        raise SystemExit(f"Prices end {last.date()}, before valid_end_date {cfg['valid_end_date']}.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{asset}.parquet"
    frame.to_parquet(path, index=False)
    log.info("Wrote %s: %d trading days, %s to %s (%d before training starts)",
             path, len(frame), frame["timestamp"].min().date(), last.date(), before)


if __name__ == "__main__":
    main()
