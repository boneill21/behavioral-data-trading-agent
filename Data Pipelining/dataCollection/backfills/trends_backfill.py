"""
Trends Backfill: Historical Google Trends Data for Behavioral Proxy Baskets
-----------------------------------------------------------------------------

One-time (or occasional) HISTORICAL backfill companion to
sentiment_proxies_source.py — that module fetches a rolling 5-year LIVE
window on every run; this script instead pulls each basket's full
history back to 2004 (Google Trends' actual data start) using EXPANDING
windows, to avoid normalization leakage into old data (see below), and
saves the raw (not yet z-scored) interest values so a later
feature-engineering step can compute leakage-free rolling z-scores per
as-of date.

READ THIS FIRST:
  - LIBRARY: uses `trendspy`, not `pytrends`, for this script
    specifically. Both were confirmed live and working as of today
    (July 2026) — a plain pytrends call over an 11-year window
    succeeded in testing, contradicting claims that it's fully broken.
    But trendspy is the actively-maintained successor (pytrends was
    archived April 2025) and ships its own request_delay/max_retries
    handling — a better fit for the ~60+ chunked requests a full
    backfill makes. sentiment_proxies_source.py's daily LIVE fetch
    deliberately still uses pytrends: it's already confirmed working,
    and there's no reason to touch code that isn't broken. This is a
    separate, new script with a separate dependency.
  - NORMALIZATION LEAKAGE: Google Trends rescales every value 0-100
    relative to the PEAK within the requested time window. Fetching
    2004-2026 in one call means a 2008 data point gets scaled against a
    peak that might not occur until 2021 — information from the future
    (relative to 2008) leaking into a "historical" value. The fix is
    EXPANDING windows: fetch 2004-<cutoff> for several cutoffs, and
    later (in feature engineering, not here) use the row from whichever
    window's cutoff is closest to, but not after, each as-of date. This
    script only collects the raw windowed data; it does NOT attempt to
    pick "the right window per date" — that's a feature-engineering
    concern, out of scope here.
  - GRANULARITY: confirmed live (see sentiment_proxies_source.py) that
    Google Trends returns real WEEKLY granularity for windows <=5
    years, but silently degrades to MONTHLY beyond that. Every window
    here except the most recent is >5 years, so expect MONTHLY rows
    for the older windows. This script does NOT resample to a common
    cadence — that's deliberately left to feature engineering, since
    resampling policy (e.g. how to turn monthly into weekly) is a
    modeling decision, not a collection one.
  - REUSES the same 7 feature-group keyword baskets as
    sentiment_proxies_source.py (imported from there, not duplicated)
    — if you add/edit a basket there, this script picks it up
    automatically, and vice versa.
  - RATE LIMITS: ~15 baskets x N expanding windows is a lot of requests
    in one run. HISTORICAL_REQUEST_DELAY_SECONDS is applied between
    every request on top of trendspy's own internal retry/backoff.
    Expect a full backfill to take several minutes, not seconds — this
    is meant to be run occasionally, not on every pipeline run.

Output: data/trends_historical_raw.csv — long format, one row per
(group, basket, keyword, window, date), rewritten in full each run
(same pattern as sentiment_proxies_weekly.csv — this isn't a daily
snapshot). Columns: group, basket, keyword, window_start, window_end,
date, interest.

Setup:
    pip install trendspy pandas

    Run standalone: python -m dataCollection.backfills.trends_backfill   (from the repo
    root — this module uses package-relative imports)
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from pathlib import Path

import pandas as pd

from ..daily.sentiment_proxies_source import ALL_BASKET_GROUPS
from ..paths import DATA_DIR

log = logging.getLogger(__name__)

TRENDS_DATA_START = dt.date(2004, 1, 1)
EXPANDING_WINDOW_STEP_YEARS = 5
HISTORICAL_REQUEST_DELAY_SECONDS = 4.0
MAX_RETRIES = 2


def generate_expanding_windows(
    start: dt.date = TRENDS_DATA_START,
    step_years: int = EXPANDING_WINDOW_STEP_YEARS,
    end: dt.date | None = None,
) -> list[tuple[dt.date, dt.date]]:
    """
    Returns [(start, cutoff), ...] expanding windows, all sharing the
    same `start` but with `cutoff` stepping forward by `step_years`
    until reaching `end` (today by default). Each window is a SEPARATE
    API request scope — see module docstring on normalization leakage.
    The final window always ends exactly at `end`, even if that's a
    partial step.
    """
    end = end or dt.date.today()
    windows = []
    cutoff = start.replace(year=start.year + step_years)
    while cutoff < end:
        windows.append((start, cutoff))
        cutoff = cutoff.replace(year=cutoff.year + step_years)
    windows.append((start, end))
    return windows


def fetch_basket_window(
    trend_client,
    keywords: list[str],
    window_start: dt.date,
    window_end: dt.date,
    geo: str = "US",
) -> pd.DataFrame | None:
    """
    Runs one interest_over_time() call for `keywords` over
    [window_start, window_end]. Returns None (logged, not raised) if
    the lookup fails even after retrying — a missing window/basket
    combo just means fewer historical rows, not a fatal error.
    """
    timeframe = f"{window_start.isoformat()} {window_end.isoformat()}"
    for attempt in range(MAX_RETRIES + 1):
        try:
            df = trend_client.interest_over_time(keywords, timeframe=timeframe, geo=geo)
        except Exception as exc:  # noqa: BLE001 - unofficial API, log and continue
            log.warning(
                "trendspy lookup failed for %s over %s (attempt %d/%d): %s",
                keywords,
                timeframe,
                attempt + 1,
                MAX_RETRIES + 1,
                exc,
            )
            if attempt < MAX_RETRIES:
                time.sleep(10)
            continue

        if df is None or df.empty:
            log.warning("trendspy returned no data for %s over %s", keywords, timeframe)
            return None

        # Windows ending "today" include an in-progress period — trendspy
        # (like pytrends) marks that with an isPartial column. Left in,
        # it gets melted in as a fake "keyword" with boolean values,
        # which silently coerces the whole interest column to object
        # dtype downstream. Drop it defensively on every window, even
        # though it typically only appears on the most recent one.
        return df.drop(columns=["isPartial"], errors="ignore")

    return None


def backfill_all(geo: str = "US") -> pd.DataFrame:
    """
    Fetches every basket in every expanding window and returns one long
    (group, basket, keyword, window_start, window_end, date, interest)
    DataFrame. A basket/window combo that fails to fetch simply
    contributes no rows, rather than aborting the whole backfill.
    """
    from trendspy import Trends

    trend_client = Trends(request_delay=HISTORICAL_REQUEST_DELAY_SECONDS)
    windows = generate_expanding_windows()
    log.info(
        "Expanding windows: %s",
        [(s.isoformat(), e.isoformat()) for s, e in windows],
    )

    total_requests = (
        sum(len(baskets) for baskets in ALL_BASKET_GROUPS.values()) * len(windows)
    )
    done = 0
    frames = []

    for group_name, baskets in ALL_BASKET_GROUPS.items():
        for basket_name, keywords in baskets.items():
            for window_start, window_end in windows:
                done += 1
                log.info(
                    "[%d/%d] Fetching %s.%s %s over %s..%s",
                    done,
                    total_requests,
                    group_name,
                    basket_name,
                    keywords,
                    window_start.isoformat(),
                    window_end.isoformat(),
                )
                df = fetch_basket_window(
                    trend_client, keywords, window_start, window_end, geo=geo
                )
                if df is not None:
                    date_col = df.index.name or "index"
                    long_df = df.reset_index().melt(
                        id_vars=date_col, var_name="keyword", value_name="interest"
                    )
                    long_df = long_df.rename(columns={date_col: "date"})
                    long_df["group"] = group_name
                    long_df["basket"] = basket_name
                    long_df["window_start"] = window_start.isoformat()
                    long_df["window_end"] = window_end.isoformat()
                    frames.append(long_df)

                if done < total_requests:
                    time.sleep(HISTORICAL_REQUEST_DELAY_SECONDS)

    if not frames:
        log.warning("No historical data collected at all.")
        return pd.DataFrame(
            columns=[
                "group",
                "basket",
                "keyword",
                "window_start",
                "window_end",
                "date",
                "interest",
            ]
        )

    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"]).dt.date.astype(str)
    return combined[
        ["group", "basket", "keyword", "window_start", "window_end", "date", "interest"]
    ]


def save_to_csv(df: pd.DataFrame, output_dir: str | Path = DATA_DIR) -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "trends_historical_raw.csv"
    df.to_csv(out_path, index=False)
    return out_path


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    df = backfill_all()
    out_path = save_to_csv(df)
    log.info("Saved %d rows to %s", len(df), out_path)


if __name__ == "__main__":
    main()
