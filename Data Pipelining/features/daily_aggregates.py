"""
Daily Aggregates: Collapse Per-Item Snapshots into One Row Per Day
--------------------------------------------------------------------

Feature-engineering step 1 (see build_dataset.py's docstring and the
project README's roadmap): each of the 4 per-item daily sources below
saves up to 50 rows for a single day, with the date encoded ONLY in
the filename (none of these CSVs have a date column of their own).
This module reads every dated file for a source, tags each row with
the date parsed from its filename, and collapses that day down to ONE
summary row — mean sentiment, item counts, engagement sums — turning
"50 headlines" into "a daily news-sentiment feature," matching what
the original feature-engineering plan calls `news_sentiment_avg` etc.

READ THIS FIRST:
  - This does NOT touch sentiment_proxies_weekly.csv,
    trends_historical_raw.csv, or news_historical_daily.csv — those
    are already time series (weekly or daily-native), not per-item
    snapshots, so there's nothing to aggregate; they're consumed as-is
    by features/build_feature_matrix.py.
  - Spotify (top50_*.csv) is deliberately NOT included here — its
    daily aggregation only makes sense once the historical + live
    files are merged into one continuous series (see
    spotify_merge.py); doing it here first would mean re-deriving it
    again right after that merge.
  - Each source's aggregate is saved SEPARATELY
    (data/features/<source>_daily.csv) rather than joined into one
    wide table — consistent with this project's "don't join at
    collection time" design (see build_dataset.py's docstring);
    joining happens in features/build_feature_matrix.py.
  - REDDIT WAS REMOVED (2026-08-12) and its aggregator with it. The
    source ran for 13 consecutive days and produced 13 header-only
    files, contributing nothing but a permanently-null column.
  - THESE FOUR SOURCES ARE ALL VERY THIN, and structurally so: none of
    them has a historical archive to backfill from (marketaux is
    quota-capped, YouTube's chart is "right now" only, Google Trends'
    RSS feed is live-only), so they accumulate exactly one week per
    week of wall-clock time and cannot be accelerated. As of 2026-08
    they cover ~2-4 weeks each against 170+ for the mood proxies. Any
    model requiring complete rows across these will have almost no
    usable history — check coverage before relying on them.
  - Filenames are matched via a fixed glob + regex per source (e.g.
    news_top_YYYY-MM-DD.csv) — if a day's file is missing (API
    outage, quota exhausted, etc.) that day is simply absent from the
    output, not filled with a zero/NaN row, since a missing file and
    "zero items collected that day" are different things this module
    has no way to distinguish from an empty file.

Setup:
    pip install pandas   (already a dependency)

    Run standalone (from "Data Pipelining/"): python -m features.daily_aggregates
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd
from .paths import DATA_DIR

log = logging.getLogger(__name__)




def _load_dated_csvs(glob_pattern: str, filename_regex: str) -> pd.DataFrame:
    """
    Reads every file in DATA_DIR matching `glob_pattern`, tags each row
    with a `snapshot_date` column parsed from the filename via
    `filename_regex` (must have one capture group, YYYY-MM-DD), and
    concatenates them. Returns an empty DataFrame (logged, not raised)
    if no files match.
    """
    pattern = re.compile(filename_regex)
    frames = []
    for path in sorted(DATA_DIR.glob(glob_pattern)):
        match = pattern.search(path.name)
        if not match:
            continue
        df = pd.read_csv(path)
        df["snapshot_date"] = match.group(1)
        frames.append(df)

    if not frames:
        log.warning("No files matched %s in %s", glob_pattern, DATA_DIR)
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def _finalize(grouped: pd.DataFrame) -> pd.DataFrame:
    """
    Coerces every column except snapshot_date to numeric before
    rounding. Needed because pandas 3.x's groupby().agg() can return
    object-dtype columns for some aggregations (observed here even for
    pure mean()/sum() results), which silently makes .round() a no-op
    and leaves ugly full-precision floats (e.g. 0.34299999999999997)
    in the output CSV.
    """
    for col in grouped.columns:
        if col != "snapshot_date":
            grouped[col] = pd.to_numeric(grouped[col], errors="coerce")
    return grouped.round(4)


def aggregate_news() -> pd.DataFrame:
    df = _load_dated_csvs("news_top_*.csv", r"news_top_(\d{4}-\d{2}-\d{2})\.csv$")
    if df.empty:
        return df
    grouped = df.groupby("snapshot_date").agg(
        article_count=("title", "count"),
        sentiment_compound_mean=("sentiment_compound", "mean"),
        provider_sentiment_score_mean=("provider_sentiment_score", "mean"),
        negative_share=("sentiment_compound", lambda s: (s < -0.05).mean()),
        positive_share=("sentiment_compound", lambda s: (s > 0.05).mean()),
    ).reset_index()
    return _finalize(grouped)


def aggregate_finance_news() -> pd.DataFrame:
    df = _load_dated_csvs(
        "finance_news_top_*.csv", r"finance_news_top_(\d{4}-\d{2}-\d{2})\.csv$"
    )
    if df.empty:
        return df
    grouped = df.groupby("snapshot_date").agg(
        article_count=("title", "count"),
        sentiment_compound_mean=("sentiment_compound", "mean"),
        provider_sentiment_avg_mean=("provider_sentiment_avg", "mean"),
        entity_count_sum=("entity_count", "sum"),
    ).reset_index()
    return _finalize(grouped)


def aggregate_trends() -> pd.DataFrame:
    df = _load_dated_csvs("trends_top_*.csv", r"trends_top_(\d{4}-\d{2}-\d{2})\.csv$")
    if df.empty:
        return df
    grouped = df.groupby("snapshot_date").agg(
        term_count=("term", "count"),
        sentiment_compound_mean=("sentiment_compound", "mean"),
        related_article_count_sum=("related_article_count", "sum"),
    ).reset_index()
    return _finalize(grouped)


def aggregate_youtube() -> pd.DataFrame:
    df = _load_dated_csvs("youtube_top_*.csv", r"youtube_top_(\d{4}-\d{2}-\d{2})\.csv$")
    if df.empty:
        return df
    grouped = df.groupby("snapshot_date").agg(
        video_count=("video_id", "count"),
        sentiment_compound_mean=("sentiment_compound", "mean"),
        view_count_sum=("view_count", "sum"),
        like_count_sum=("like_count", "sum"),
        comment_count_sum=("comment_count", "sum"),
    ).reset_index()
    return _finalize(grouped)


AGGREGATORS = {
    "news": aggregate_news,
    "finance_news": aggregate_finance_news,
    "trends": aggregate_trends,
    "youtube": aggregate_youtube,
}


def save_to_csv(df: pd.DataFrame, name: str, output_dir: str = "data/features") -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / f"{name}_daily.csv"
    df.to_csv(out_path, index=False, float_format="%.4f")
    return out_path


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    for name, fn in AGGREGATORS.items():
        df = fn()
        if df.empty:
            log.warning("Source '%s': no data to aggregate, skipping save.", name)
            continue
        out_path = save_to_csv(df, name)
        log.info("Source '%s': saved %d daily rows to %s", name, len(df), out_path)


if __name__ == "__main__":
    main()
