"""
Turn the agent's daily inputs into one row per trading week.

    datasets/price/{ASSET}.parquet       -> datasets/weekly/price/{ASSET}.parquet
    datasets/guidance/{ASSET}.parquet    -> datasets/weekly/guidance/{ASSET}.parquet
    datasets/guidance_thesis/{ASSET}.parquet -> datasets/weekly/guidance_thesis/{ASSET}.parquet
    datasets/news/{ASSET}.parquet        -> datasets/weekly/news/{ASSET}.parquet
    datasets/news_stub/{ASSET}.parquet   -> datasets/weekly/news_stub/{ASSET}.parquet
(each input is optional except prices; missing ones are skipped)

FinAgent counts everything in rows: the environment steps one price row at a
time, and its horizons and windows are row counts. So feeding it weekly bars
makes every step a week without changing the vendored code.

Rules:
- A bar covers one W-FRI week. It is stamped with the week's LAST TRADING DAY
  (a Thursday when Friday is a holiday): open = first open, close / adj_close
  = last, high / low = extremes, volume = sum. The agent decides after that
  close.
- The final week is dropped unless it ends on a Friday, because the data may
  stop mid-week and a partial bar would pose as a full one.
- News and guidance dated d go to the FIRST bar on or after d, so nothing
  reaches the agent before it existed. FinAgent matches both to the step by
  exact date, so each item is restamped with that bar's date. Every news item
  is kept; for guidance, the latest row on or before each bar is kept.

Run from agent/ after fetch_prices.py, build_guidance.py (and stub_news.py):
    .venv/bin/python harness/build_weekly.py
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from build_guidance import config_literals

AGENT = Path(__file__).resolve().parents[1]
DATASETS = AGENT / "datasets"
WEEKLY = DATASETS / "weekly"
EVENT_SOURCES = ("guidance", "guidance_thesis", "news", "news_stub")
log = logging.getLogger("build_weekly")


def weekly_bars(daily: pd.DataFrame) -> pd.DataFrame:
    """One OHLCV row per W-FRI week, stamped with its last trading day."""
    df = daily.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    df["week"] = df["timestamp"].dt.to_period("W-FRI")
    bars = df.groupby("week").agg(
        timestamp=("timestamp", "last"), open=("open", "first"), high=("high", "max"),
        low=("low", "min"), close=("close", "last"), adj_close=("adj_close", "last"),
        volume=("volume", "sum"))
    if bars["timestamp"].iloc[-1].dayofweek != 4:
        log.info("dropping the final week ending %s: it may be incomplete",
                 bars["timestamp"].iloc[-1].date())
        bars = bars.iloc[:-1]
    return bars.reset_index(drop=True)[["timestamp", "open", "high", "low", "close", "adj_close", "volume"]]


def to_bar_dates(events: pd.DataFrame, bar_dates: pd.Series) -> pd.DataFrame:
    """Restamp each event with the first bar date on or after it; drop events after the last bar."""
    out = events.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.normalize()
    dates = pd.DatetimeIndex(sorted(bar_dates))
    position = dates.searchsorted(out["timestamp"], side="left")
    out = out[position < len(dates)].copy()
    out["timestamp"] = dates[position[position < len(dates)]]
    return out


def latest_per_bar(events: pd.DataFrame, original: pd.Series) -> pd.DataFrame:
    """For guidance: keep only the most recent daily row assigned to each bar."""
    ordered = events.assign(_source_date=original.loc[events.index]).sort_values("_source_date")
    latest = ordered.drop_duplicates("timestamp", keep="last").drop(columns="_source_date")
    return latest.sort_values("timestamp").reset_index(drop=True)


def build(asset: str, look_back: int, train_start: str) -> None:
    daily = pd.read_parquet(DATASETS / "price" / f"{asset}.parquet")
    bars = weekly_bars(daily)
    before = int((bars["timestamp"] < pd.Timestamp(train_start)).sum())
    if before < look_back:
        raise SystemExit(f"Only {before} weekly bars before train_start_date {train_start}; the "
                         f"environment looks back {look_back}. Fetch earlier prices (fetch_prices.py).")
    (WEEKLY / "price").mkdir(parents=True, exist_ok=True)
    bars.to_parquet(WEEKLY / "price" / f"{asset}.parquet", index=False)
    log.info("price: %d daily rows -> %d weekly bars, %s to %s (%d before training)", len(daily),
             len(bars), bars["timestamp"].iloc[0].date(), bars["timestamp"].iloc[-1].date(), before)

    for source in EVENT_SOURCES:
        path = DATASETS / source / f"{asset}.parquet"
        if not path.exists():
            log.info("%s: no daily file, skipped", source)
            continue
        events = pd.read_parquet(path)
        original = pd.to_datetime(events["timestamp"]).dt.normalize()
        weekly = to_bar_dates(events, bars["timestamp"])
        if source.startswith("guidance"):
            weekly = latest_per_bar(weekly, original)
        (WEEKLY / source).mkdir(parents=True, exist_ok=True)
        weekly.to_parquet(WEEKLY / source / f"{asset}.parquet", index=False)
        log.info("%s: %d daily rows -> %d rows on %d bars", source, len(events), len(weekly),
                 weekly["timestamp"].nunique())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-6s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--config", default="configs/exp/trading/SPY.py")
    args = ap.parse_args()
    cfg = config_literals(AGENT / args.config)
    if cfg.get("bar") != "week":
        raise SystemExit(f"{args.config} does not set bar = \"week\"")
    build(cfg["selected_asset"], cfg["look_back_days"], cfg["train_start_date"])


if __name__ == "__main__":
    main()
