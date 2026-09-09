"""
Trends Reconcile: Historical Google Trends Raw Data -> Monthly Indices
--------------------------------------------------------------------------

Feature-engineering step 2 (see build_dataset.py's docstring and the
project README's roadmap): turns trends_historical_raw.csv (raw,
multi-window, per-keyword interest values from trends_backfill.py)
into the same kind of z-scored basket indices + composites that
sentiment_proxies_source.py already produces for the live rolling
5-year window — but covering the full 2004-present history.

READ THIS FIRST:
  - WINDOW SELECTION: trends_historical_raw.csv has each keyword's
    interest value recorded under MULTIPLE overlapping windows (all
    starting 2004-01-01, ending 2009/2014/2019/2024/today — see
    trends_backfill.py's docstring on why: Google Trends re-normalizes
    0-100 relative to the peak within whatever range you request, so a
    single 2004-2026 request would leak 2020s peaks into 2000s values).
    For each date, this script picks the row from the SMALLEST window
    whose end is >= that date — the tightest-fitting window that still
    covers it, minimizing (but not eliminating — this is a documented,
    accepted tradeoff of using only 5 discrete windows) how much extra
    future data influenced that date's normalization.
  - GRANULARITY: after window selection, every keyword's series is
    resampled to MONTHLY (mean of whatever raw points fall in that
    month) — a deliberate choice over keeping native weekly/monthly
    granularity or upsampling monthly to fake-weekly, made explicitly
    because older windows are monthly-native and forcing a consistent
    cadence across the full 2004-present series matters more here than
    preserving extra resolution on the well-covered recent years. This
    means the OUTPUT of this script has monthly rows, NOT weekly rows
    like sentiment_proxies_weekly.csv (the live file) — the two are
    related but not directly row-alignable without resampling one of
    them; that's left to whatever does final feature-matrix assembly.
  - Z-SCORING reuses rolling_zscore() from sentiment_proxies_source.py
    (not reimplemented here), with a 3-MONTH window / 1-month
    min_periods — the monthly equivalent of that module's 13-week/
    4-week weekly parameters (13 weeks ~ 3 months).
  - INDEX/COMPOSITE FORMULAS are the exact same functions
    sentiment_proxies_source.py uses for the live path
    (COMPUTE_GROUP_FUNCTIONS, compute_composites) — this script only
    handles getting historical data into the same shape
    (date-indexed, one column per keyword, z-scored) that those
    functions already expect; the formulas themselves live in exactly
    one place.
  - This does NOT splice with the live sentiment_proxies_weekly.csv
    into one file — they're at different cadences (monthly vs weekly)
    and produced by genuinely different pipelines (multi-window
    historical reconstruction vs. single rolling-window live fetch).
    Final splicing/joining is a final-feature-matrix-assembly concern,
    not this script's.
  - NEW GRANULARITY DISCOVERY (confirmed live): Google Trends degrades
    further than the previously-known "monthly beyond ~5 years" — the
    full ~22.5-year "today" window (2004-2026) came back with only 23
    total data points, i.e. roughly YEARLY, not monthly. Since every
    window shares the same 2004 start (by design, for leakage
    avoidance), any window reaching "today" is necessarily huge and
    hits this. Practical effect: 2024-2026 rows in this script's
    output are sparse (2024-01, 2025-01, 2026-01 only, confirmed live
    — nothing in between). This is NOT a bug and NOT worth chasing
    with a narrower window scheme: that period is exactly what the
    live sentiment_proxies_weekly.csv already covers at full weekly
    quality, and is expected to supersede this file's 2024+ rows
    during final splicing. Everything before 2024 is solid — 241
    continuous monthly rows confirmed, only the expected single
    warmup-month's worth of NaNs.

Output: data/trends_reconciled_monthly.csv — one row per month, columns
= every group's indices/ratios + the 4 cross-feature composites.
Rewritten in full each run.

Setup:
    pip install pandas   (already a dependency)
    Run dataCollection/backfills/trends_backfill.py at least once first (needs
    data/trends_historical_raw.csv to exist).

    Run standalone (from "Data Pipelining/"): python -m features.trends_reconcile
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .paths import DATA_DIR
from dataCollection.daily.sentiment_proxies_source import (
    ALL_BASKET_GROUPS,
    COMPUTE_GROUP_FUNCTIONS,
    compute_composites,
    rolling_zscore,
)

log = logging.getLogger(__name__)

RAW_PATH = DATA_DIR / "trends_historical_raw.csv"

# Monthly equivalent of sentiment_proxies_source.py's weekly
# ROLLING_WINDOW_WEEKS=13 / MIN_PERIODS_WEEKS=4 (13 weeks ~ 3 months).
ROLLING_WINDOW_MONTHS = 3
MIN_PERIODS_MONTHS = 1


def select_tightest_window(df: pd.DataFrame) -> pd.DataFrame:
    """
    For every (group, basket, keyword, date), keeps only the row from
    the window with the SMALLEST window_end — see module docstring.
    Every row in trends_historical_raw.csv already satisfies
    date <= window_end (that's what "fetched under that window" means),
    so this is purely a pick-the-tightest-fit dedup, not a filter.
    """
    df = df.copy()
    df["window_end"] = pd.to_datetime(df["window_end"])
    df = df.sort_values("window_end")
    return df.drop_duplicates(subset=["group", "basket", "keyword", "date"], keep="first")


def resample_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Averages raw interest to one value per (keyword, month)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    return (
        df.groupby(["group", "basket", "keyword", "month"])["interest"]
        .mean()
        .reset_index()
    )


def zscore_and_pivot(monthly: pd.DataFrame, keywords: list[str]) -> pd.DataFrame:
    """
    Pivots one group's monthly long data to wide (index=month, columns=
    keyword), then rolling-z-scores each keyword column independently —
    same shape fetch_and_zscore_baskets() produces for the live path,
    so COMPUTE_GROUP_FUNCTIONS can consume it unchanged.
    """
    sub = monthly[monthly["keyword"].isin(keywords)]
    wide = sub.pivot_table(index="month", columns="keyword", values="interest")
    wide = wide.sort_index()
    zscored = wide.apply(
        lambda s: rolling_zscore(s, window=ROLLING_WINDOW_MONTHS, min_periods=MIN_PERIODS_MONTHS)
    )
    zscored.index.name = "week_ending"  # matches what COMPUTE_GROUP_FUNCTIONS expects
    return zscored


def reconcile() -> pd.DataFrame:
    if not RAW_PATH.exists():
        log.warning(
            "%s not found — run `python -m dataCollection.backfills.trends_backfill` first.", RAW_PATH
        )
        return pd.DataFrame()

    raw = pd.read_csv(RAW_PATH)
    log.info("Loaded %d raw rows from %s", len(raw), RAW_PATH)

    deduped = select_tightest_window(raw)
    log.info("%d rows after tightest-window selection", len(deduped))

    monthly = resample_monthly(deduped)
    log.info("%d (keyword, month) rows after monthly resampling", len(monthly))

    frames = []
    for group_name, baskets in ALL_BASKET_GROUPS.items():
        keywords = [kw for basket in baskets.values() for kw in basket]
        z = zscore_and_pivot(monthly, keywords)
        compute_fn = COMPUTE_GROUP_FUNCTIONS[group_name]
        group_df = compute_fn(z)
        if group_df.empty:
            log.warning("Group '%s' produced no data.", group_name)
        else:
            frames.append(group_df)

    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        log.warning("All groups produced no data — nothing to save.")
        return pd.DataFrame()

    combined = pd.concat(non_empty, axis=1, join="outer").sort_index()
    combined = compute_composites(combined)
    combined.index.name = "month"
    return combined


def save_to_csv(df: pd.DataFrame, output_dir: str | Path = DATA_DIR) -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "trends_reconciled_monthly.csv"
    out_df = df.reset_index()
    out_df["month"] = pd.to_datetime(out_df["month"]).dt.date.astype(str)
    out_df.to_csv(out_path, index=False)
    return out_path


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    df = reconcile()
    if df.empty:
        log.warning("Nothing to save.")
        return
    out_path = save_to_csv(df)
    log.info("Saved %d monthly rows to %s", len(df), out_path)


if __name__ == "__main__":
    main()
