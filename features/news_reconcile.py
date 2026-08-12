"""
News Reconcile: Combine Historical GDELT + Live VADER News Signals
------------------------------------------------------------------------

Feature-engineering step 3 (see build_dataset.py's docstring and the
project README's roadmap): assembles GDELT's historical daily
tone/volume (news_historical_daily.csv, from news_backfill.py) and the
live daily VADER-scored top-headlines aggregate
(data/features/news_daily.csv, from features/daily_aggregates.py) into
one date-joinable table.

READ THIS FIRST:
  - THESE ARE KEPT AS SEPARATE COLUMNS, NOT BLENDED INTO ONE SCORE —
    deliberate. GDELT's avg_tone (roughly -100..100) is computed over
    essentially all US news coverage GDELT monitors that day; the
    VADER columns are computed over APITube's ~50 "top" headlines,
    scored with a general-purpose lexicon. Different scale, different
    sampling methodology, different editorial selection (broad
    monitoring vs. a ranked top-50). Forcing these into a single
    number would require an arbitrary, unjustified weighting between
    two different instruments measuring related-but-distinct things —
    a downstream model can learn how to weight them itself far better
    than a hardcoded formula here could guess. Column names are
    prefixed (gdelt_/vader_) specifically so this is never ambiguous
    downstream.
  - PRACTICALLY NO DATE OVERLAP (as of this run): GDELT's historical
    file covers 2015-2026 (with real gaps — see news_backfill.py's
    docstring); the live VADER aggregate only has rows since this
    project started daily collection (~July 2026). The outer join
    below will show NaN in one side for nearly every row right now —
    expected, not a bug. This will fill in naturally as the daily
    pipeline keeps running.
  - GDELT's `avg_tone` specifically still has real gaps (some years
    entirely missing — see news_historical_daily.csv / this project's
    known caveats) due to persistent, severe rate limiting on GDELT's
    DOC API. `volume_pct` is more complete. Both are included as-is;
    missing years are just NaN rows, not filled or interpolated.

Output: data/news_reconciled_daily.csv — one row per date, columns:
date, gdelt_avg_tone, gdelt_volume_pct, vader_article_count,
vader_sentiment_compound_mean, vader_provider_sentiment_score_mean,
vader_negative_share, vader_positive_share. Rewritten in full each run.

Setup:
    pip install pandas   (already a dependency)
    Run sources/news_backfill.py and features/daily_aggregates.py
    first (this script just joins their outputs).

    Run standalone (from the repo root): python -m features.news_reconcile
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

GDELT_PATH = Path("data") / "news_historical_daily.csv"
VADER_PATH = Path("data") / "features" / "news_daily.csv"

VADER_RENAME = {
    "article_count": "vader_article_count",
    "sentiment_compound_mean": "vader_sentiment_compound_mean",
    "provider_sentiment_score_mean": "vader_provider_sentiment_score_mean",
    "negative_share": "vader_negative_share",
    "positive_share": "vader_positive_share",
}


def reconcile() -> pd.DataFrame:
    frames = []

    if GDELT_PATH.exists():
        gdelt = pd.read_csv(GDELT_PATH)
        gdelt_wide = gdelt.pivot_table(index="date", columns="metric", values="value")
        gdelt_wide = gdelt_wide.rename(
            columns={"avg_tone": "gdelt_avg_tone", "volume_pct": "gdelt_volume_pct"}
        )
        frames.append(gdelt_wide)
        log.info("Loaded %d GDELT historical days from %s", len(gdelt_wide), GDELT_PATH)
    else:
        log.warning("%s not found — run sources/news_backfill.py first.", GDELT_PATH)

    if VADER_PATH.exists():
        vader = pd.read_csv(VADER_PATH)
        vader = vader.rename(columns={"snapshot_date": "date", **VADER_RENAME})
        vader = vader.set_index("date")
        frames.append(vader)
        log.info("Loaded %d live VADER-aggregate days from %s", len(vader), VADER_PATH)
    else:
        log.warning(
            "%s not found — run features/daily_aggregates.py first.", VADER_PATH
        )

    if not frames:
        log.warning("Nothing to reconcile — no inputs found.")
        return pd.DataFrame()

    combined = pd.concat(frames, axis=1, join="outer").sort_index()
    combined.index.name = "date"
    return combined


def save_to_csv(df: pd.DataFrame, output_dir: str = "data") -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "news_reconciled_daily.csv"
    df.reset_index().to_csv(out_path, index=False)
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
    log.info(
        "Saved %d rows to %s (%s to %s)",
        len(df),
        out_path,
        df.index.min(),
        df.index.max(),
    )


if __name__ == "__main__":
    main()
