"""
News Reconcile: Join Every Historical + Live News Signal by Date
------------------------------------------------------------------------

Feature-engineering step 3 (see build_dataset.py's docstring and the
project README's roadmap): assembles all four news signals into one
date-joinable table. They come from three different collectors and are
NEVER blended into a single score:

  gdelt_bq_*     daily tone/volume from the gdelt-bq BigQuery public
                 dataset (dataCollection/backfills/gdelt_bq_backfill.py). The best of
                 the four: uniform daily coverage 2015-02 to present.
  gdelt_*        daily tone/volume from GDELT's DOC API
                 (now dataCollection/backfills/gdelt_bq_backfill.py). LEGACY — kept because it
                 exists, but it is a `sourcecountry:US` slice with real
                 multi-year holes (avg_tone is entirely absent for 2023
                 and 2024) caused by rate limiting so severe the
                 endpoint is effectively unusable for backfilling.
  vader_hist_*   weekly VADER-scored GDELT article titles
                 (dataCollection/backfills/news_vader_backfill.py), broadcast across
                 each week's 7 days.
  vader_*        the live daily VADER-scored top-headline aggregate
                 (data/features/news_daily.csv, via daily_aggregates.py).

READ THIS FIRST:
  - THESE ARE KEPT AS SEPARATE COLUMNS, NOT BLENDED INTO ONE SCORE —
    deliberate, and the rule the whole module is organised around.
    They measure a related thing (how negative was the news) with
    different instruments: GDELT's tone is computed over essentially
    every article it monitors, while the VADER columns score ~50 "top"
    headlines with a general-purpose lexicon on a different scale;
    within GDELT, the BigQuery series covers all monitored articles
    while the DOC API series covers a `sourcecountry:US` query; and
    vader_hist_* samples up to 250 titles per WEEK against the live
    columns' ~50 per DAY. Forcing any of these together would require
    an arbitrary weighting between different instruments, and would put
    a discontinuity at each join date that reads as a real shift in
    news sentiment. A downstream model can learn the weighting far
    better than a hardcoded formula here could guess. Every column is
    prefixed so the provenance is never ambiguous.
  - COVERAGE IS UNEVEN BY DESIGN, NOT BY ACCIDENT. gdelt_bq_* covers
    ~99% of weeks; gdelt_avg_tone under half; vader_hist_* only as far
    as its rate-limited backfill has reached; vader_* only since daily
    collection began. The outer join therefore leaves real NaN in most
    rows for most columns — expected. Prefer gdelt_bq_* and treat the
    DOC API columns as legacy.
  - NOTHING HERE IS FILLED OR INTERPOLATED. Missing days stay missing;
    features/build_feature_matrix.py decides what (if anything) to
    forward-fill and applies explicit staleness caps when it does.

Output: data/news_reconciled_daily.csv — one row per date, columns:
date, gdelt_avg_tone, gdelt_volume_pct, vader_article_count,
vader_sentiment_compound_mean, vader_provider_sentiment_score_mean,
vader_negative_share, vader_positive_share. Rewritten in full each run.

Setup:
    pip install pandas   (already a dependency)
    Run dataCollection/backfills/gdelt_bq_backfill.py and features/daily_aggregates.py
    first (this script just joins their outputs).

    Run standalone (from "Data Pipelining/"): python -m features.news_reconcile
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from .paths import DATA_DIR

log = logging.getLogger(__name__)

GDELT_PATH = DATA_DIR / "news_historical_daily.csv"
VADER_PATH = DATA_DIR / "features" / "news_daily.csv"
VADER_HIST_PATH = DATA_DIR / "news_vader_historical_weekly.csv"

VADER_RENAME = {
    "article_count": "vader_article_count",
    "sentiment_compound_mean": "vader_sentiment_compound_mean",
    "provider_sentiment_score_mean": "vader_provider_sentiment_score_mean",
    "negative_share": "vader_negative_share",
    "positive_share": "vader_positive_share",
}


VADER_HIST_RENAME = {
    "article_count": "vader_hist_article_count",
    "sentiment_compound_mean": "vader_hist_sentiment_compound_mean",
    "sentiment_pos_mean": "vader_hist_sentiment_pos_mean",
    "sentiment_neg_mean": "vader_hist_sentiment_neg_mean",
    "negative_share": "vader_hist_negative_share",
    "positive_share": "vader_hist_positive_share",
}


def _load_vader_historical() -> pd.DataFrame | None:
    """
    Loads dataCollection/backfills/news_vader_backfill.py's WEEKLY output and spreads
    each week's value across the 7 days that week covers.

    KEPT AS SEPARATE `vader_hist_*` COLUMNS, NOT BLENDED into the live
    `vader_*` ones — same principle this module already applies to
    GDELT vs. live VADER. Although both are VADER-scored, they sample
    very differently: the live columns score ~50 top headlines per day
    from APITube, while these score up to 250 GDELT article titles per
    WEEK. Averaging two different sampling regimes into one column
    would create a discontinuity at the join date that looks like a
    real change in news sentiment.

    BROADCAST ACROSS THE WEEK, NOT FORWARD-FILLED. Each value is a
    weekly aggregate, so it genuinely describes all 7 of its own days;
    assigning it to those days states what was measured. It is NOT
    carried past its own week — that would be forward-filling, which
    build_feature_matrix.py handles separately and with explicit
    staleness caps.
    """
    if not VADER_HIST_PATH.exists():
        log.warning(
            "%s not found — run `python -m dataCollection.backfills.news_vader_backfill` to "
            "add historical VADER news sentiment (the live vader_* columns "
            "only start when daily collection began).", VADER_HIST_PATH,
        )
        return None

    weekly = pd.read_csv(VADER_HIST_PATH)
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])
    weekly = weekly.rename(columns=VADER_HIST_RENAME)
    keep = [c for c in VADER_HIST_RENAME.values() if c in weekly.columns]

    daily = []
    for _, row in weekly.iterrows():
        for offset in range(7):
            record = {"date": row["week_start"] + pd.Timedelta(days=offset)}
            record.update({c: row[c] for c in keep})
            daily.append(record)
    frame = pd.DataFrame(daily)
    frame["date"] = frame["date"].dt.date.astype(str)
    frame = frame.set_index("date").sort_index()
    log.info(
        "Loaded %d historical VADER weeks from %s -> %d daily rows",
        len(weekly), VADER_HIST_PATH, len(frame),
    )
    return frame


def reconcile() -> pd.DataFrame:
    frames = []

    if GDELT_PATH.exists():
        gdelt = pd.read_csv(GDELT_PATH)
        gdelt_wide = gdelt.pivot_table(index="date", columns="metric", values="value")
        gdelt_wide = gdelt_wide.rename(
            columns={
                "avg_tone": "gdelt_avg_tone",
                "volume_pct": "gdelt_volume_pct",
                # From dataCollection/backfills/gdelt_bq_backfill.py. Deliberately NOT
                # merged into gdelt_avg_tone: the DOC API series is tone
                # for a `sourcecountry:US` query, while the BigQuery
                # series is tone across everything GDELT monitored that
                # day (GKG has no source-country column). Same corpus,
                # different slice — so they stay separate columns and a
                # model decides how to weight them, exactly as this
                # module already does for GDELT vs. VADER. The BigQuery
                # series is the more complete one: uniform 2015-02 to
                # present, with none of the DOC API version's holes
                # (gdelt_avg_tone is entirely missing 2023 and 2024).
                "avg_tone_bq": "gdelt_bq_avg_tone",
                "volume_bq": "gdelt_bq_volume",
            }
        )
        frames.append(gdelt_wide)
        log.info("Loaded %d GDELT historical days from %s", len(gdelt_wide), GDELT_PATH)
    else:
        log.warning("%s not found — run "
                    "`python -m dataCollection.backfills.gdelt_bq_backfill` first.",
                    GDELT_PATH)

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

    vader_hist = _load_vader_historical()
    if vader_hist is not None:
        frames.append(vader_hist)

    if not frames:
        log.warning("Nothing to reconcile — no inputs found.")
        return pd.DataFrame()

    combined = pd.concat(frames, axis=1, join="outer").sort_index()
    combined.index.name = "date"
    return combined


def save_to_csv(df: pd.DataFrame, output_dir: str | Path = DATA_DIR) -> Path:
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
