"""
Feature Matrix: Final Wide-Matrix Assembly for XGBoost Modeling
--------------------------------------------------------------------

Feature-engineering step 5 (see README's roadmap) — the last step,
joining everything from steps 1-4 into one model-ready, daily,
date-indexed table.

THIS FILE IS THE FEATURE SIDE ONLY. Its output pairs with
data/regime_labels_weekly.csv (from labels/), which is built from
realized asset prices and describes the week AFTER the features. The
two are joined on week_ending at model-training time and must never be
merged here — see labels/__init__.py for why that boundary is a
directory boundary rather than a convention.

Coverage is very uneven across sources and it matters more than any
single column: the mood proxies and gdelt_bq_* cover ~99% of weeks,
Spotify under half (a permanent ~20-month gap), and the live per-item
sources 2-4 weeks each. Requiring complete rows across everything
leaves almost no usable history, so prefer models that tolerate NaN
(XGBoost does natively) and check per-column coverage before trusting
a feature.

READ THIS FIRST:
  - SPOTIFY (top50_full_history.csv) IS AGGREGATED TO ONE ROW/DAY HERE
    FOR THE FIRST TIME — region='US' only ('World' is just 4 recent
    live days, not a usable series). Mean audio features
    (energy/danceability/loudness/valence, using the already-
    consolidated _final columns), mean popularity, summed streams
    (only populated in the 'live' era — 'streams' is comma-formatted
    text in the source file and is coerced to numeric here), mean
    days_on_chart/peak_rank (live era only), explicit share, and
    chart_turnover (share of today's 50 track_ids that were NOT in
    the immediately preceding available day's top 50 — a proxy for
    how much the chart itself is churning). This is the target side
    of the matrix.
  - EVERY MOOD-SIGNAL SOURCE IS FORWARD-FILLED TO DAILY, NEVER
    INTERPOLATED — interpolation would need the next real observation
    to draw a line to, which means every filled day would be
    influenced by data that didn't exist yet on that day. Forward-fill
    only ever uses what was already known. See `_ffill_with_cap()`.
  - EVERY FORWARD-FILLED GROUP GETS A CAPPED FILL, NOT UNBOUNDED —
    each group's `_stale_days` companion column reports how many days
    old the carried-forward value is; once that exceeds the group's
    `max_gap_days`, the value reverts to NaN instead of carrying an
    increasingly stale reading forever. Caps (tuned to each source's
    intended cadence):
      * mood proxy baskets (spliced trends, see below): 40 days
        (covers a normal monthly-cadence gap in the pre-2021
        historical portion; a real multi-month gap still shows NaN)
      * per-item daily aggregates (finance_news/trends-topics/
        youtube, and the VADER half of news): 5 days
        (these are meant to be genuinely daily; a longer gap means a
        real collection outage, not routine day-to-day noise)
  - GDELT (`gdelt_avg_tone`/`gdelt_volume_pct`, from
    news_reconciled_daily.csv) IS NOT FORWARD-FILLED AT ALL — it's
    already daily-native. Its real multi-year gaps (avg_tone is
    missing 2015/2016/2023/2024 — the old DOC-API collector was rate-limited
    into partial coverage, which is why BigQuery replaced it)
    are left as true NaN on purpose; forward-filling a multi-year gap
    would fabricate a year of fake tone data.
  - TRENDS SPLICING: the live sentiment_proxies_weekly.csv (weekly,
    2021-07-25+) takes priority over trends_reconciled_monthly.csv
    (monthly historical, 2003-2026) for any date it covers; the
    monthly file only contributes dates strictly before the live
    file's first date. The two are concatenated at their native
    (unfilled) cadence BEFORE forward-filling — mixing an
    already-filled weekly series with an already-filled monthly
    series would blend two different rolling z-score windows on the
    same calendar day. FIXED 2026-08-12: the live file was long
    believed to be permanently missing 5 index/ratio columns the
    historical file has (escapism_index, relationship_stress_index,
    family_planning_confidence, family_confidence_ratio,
    wedding_confidence_index), described as "not in the live
    collection's scope." That was wrong — they were casualties of
    sentiment_proxies_source.py rewriting its whole file each run and
    dropping whichever Google Trends baskets failed that day. With
    that writer now merging instead of overwriting, all 5 are present
    and 100% populated across the matrix, and they are legitimate
    model features.
  - NEWS: data/features/news_daily.csv (live VADER daily aggregate)
    is NOT loaded separately here — it's already folded into
    news_reconciled_daily.csv's vader_* columns (see
    news_reconcile.py). Loading both would double-count the same
    underlying rows under different names.
  - COLUMN PREFIXING: finance_news/trends-topics/youtube daily
    aggregates all reuse generic column names (e.g.
    'sentiment_compound_mean' appears in all four). Each group is
    prefixed with its source name (finance_/trend_topic_/youtube_/
    before merging so nothing silently collides.
  - DERIVED FEATURES (lag_1/7/30, delta_1/7, rolling_mean_7/30, and a
    rolling-z-score spike_flag) are generated for a curated set of
    "key" columns — the target aggregates plus the headline mood
    signals — not literally every column in the matrix. Generating
    ~7 derived columns per raw column across all ~40 raw columns would
    roughly 8x the matrix width for little practical benefit; the key
    list covers what a first XGBoost pass would actually want lagged.
    All lag/rolling windows are trailing (use only current + past
    rows) — no future leakage in the derived features themselves.
    NOTE: the target columns' OWN rolling/lag features are included
    unshifted alongside the raw target — it's on whoever builds the
    model to decide the prediction target (e.g. shift it forward a
    day) and treat same-day derived target columns as leakage if used
    naively as X for same-day y.
  - Final matrix spans every calendar day from Spotify's first to
    last snapshot date (2023-05-18 to today), INCLUDING the documented
    ~20-month 2024-11-27..2026-07-25 gap as NaN target rows — not
    dropped, so a model/analysis can distinguish "no chart data that
    day" from "chart data present but no signal."

Output: data/feature_matrix.csv — one row per calendar day.

Setup:
    pip install pandas   (already a dependency)
    Run steps 1-4 first (features/daily_aggregates.py,
    features/trends_reconcile.py, features/news_reconcile.py,
    features/spotify_merge.py) — this script only joins their outputs.

    Run standalone (from "Data Pipelining/"): python -m features.build_feature_matrix
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from .paths import DATA_DIR

log = logging.getLogger(__name__)


FEATURES_DIR = DATA_DIR / "features"

SPOTIFY_PATH = DATA_DIR / "top50_full_history.csv"
TRENDS_MONTHLY_PATH = DATA_DIR / "trends_reconciled_monthly.csv"
TRENDS_WEEKLY_PATH = DATA_DIR / "sentiment_proxies_weekly.csv"
NEWS_RECONCILED_PATH = DATA_DIR / "news_reconciled_daily.csv"

GDELT_COLUMNS = [
    "gdelt_avg_tone",
    "gdelt_volume_pct",
    # From BigQuery (dataCollection/backfills/gdelt_bq_backfill.py) — a separate,
    # more complete tone series; see news_reconcile.py on why it is
    # not blended into gdelt_avg_tone. Like the others here it is
    # daily-native and so is never forward-filled.
    "gdelt_bq_avg_tone",
    "gdelt_bq_volume",
]
VADER_COLUMNS = [
    "vader_article_count",
    "vader_sentiment_compound_mean",
    "vader_provider_sentiment_score_mean",
    "vader_negative_share",
    "vader_positive_share",
]

# From dataCollection/backfills/news_vader_backfill.py via features/news_reconcile.py.
# Kept SEPARATE from VADER_COLUMNS (never blended) — same lexicon, very
# different sampling: the live columns score ~50 APITube headlines per
# day, these score up to 250 GDELT article titles per week. They are also
# NOT forward-filled on the 5-day daily-source cap, because they are a
# weekly signal already broadcast across its own 7 days by
# news_reconcile.py; re-filling them would carry a week's value into the
# next week and hide genuine collection gaps.
VADER_HIST_COLUMNS = [
    "vader_hist_article_count",
    "vader_hist_sentiment_compound_mean",
    "vader_hist_sentiment_pos_mean",
    "vader_hist_sentiment_neg_mean",
    "vader_hist_negative_share",
    "vader_hist_positive_share",
]

# (daily_aggregates.py output name, column prefix)
DAILY_ITEM_SOURCES = [
    ("finance_news", "finance_"),
    ("trends", "trend_topic_"),
    ("youtube", "youtube_"),
]

MOOD_PROXY_MAX_GAP_DAYS = 40
DAILY_ITEM_MAX_GAP_DAYS = 5

KEY_DERIVED_COLUMNS = [
    # target / chart-side
    "energy_mean",
    "danceability_mean",
    "loudness_mean",
    "valence_mean",
    "popularity_mean",
    "streams_sum",
    "chart_turnover",
    # headline mood signals
    "gdelt_avg_tone",
    "gdelt_volume_pct",
    "vader_sentiment_compound_mean",
    "overall_confidence_index",
    "escapism_composite",
    "desperation_composite",
    "future_commitment_composite",
    "fear_greed_ratio",
    "asset_spectrum_zscore",
]
LAG_DAYS = (1, 7, 30)
DELTA_DAYS = (1, 7)
ROLLING_WINDOWS = (7, 30)
SPIKE_WINDOW = 14
SPIKE_MIN_PERIODS = 3
SPIKE_Z_THRESHOLD = 2.0


def aggregate_spotify_daily(region: str = "US") -> pd.DataFrame:
    """One row per calendar day: mean audio features, chart turnover, etc."""
    df = pd.read_csv(SPOTIFY_PATH, low_memory=False)
    df = df[df["region"] == region].copy()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["streams"] = pd.to_numeric(
        df["streams"].astype(str).str.replace(",", "", regex=False), errors="coerce"
    )
    df["explicit_num"] = df["explicit"].map({True: 1.0, False: 0.0})

    grouped = df.groupby("snapshot_date").agg(
        track_count=("rank", "count"),
        energy_mean=("energy_final", "mean"),
        danceability_mean=("danceability_final", "mean"),
        loudness_mean=("loudness_final", "mean"),
        valence_mean=("valence_final", "mean"),
        popularity_mean=("popularity", "mean"),
        streams_sum=("streams", lambda s: s.sum(min_count=1)),
        days_on_chart_mean=("days_on_chart", "mean"),
        peak_rank_mean=("peak_rank", "mean"),
        explicit_share=("explicit_num", "mean"),
    )

    track_sets = (
        df.groupby("snapshot_date")["track_id"].apply(lambda s: set(s.dropna())).sort_index()
    )
    turnover = []
    prev_set = None
    for date_idx, track_set in track_sets.items():
        if prev_set is None or not track_set:
            turnover.append(float("nan"))
        else:
            turnover.append(len(track_set - prev_set) / len(track_set))
        prev_set = track_set
    grouped["chart_turnover"] = pd.Series(turnover, index=track_sets.index)

    return grouped.sort_index()


def _ffill_with_cap(
    sparse: pd.DataFrame, full_index: pd.DatetimeIndex, max_gap_days: int, stale_col: str
) -> pd.DataFrame:
    """
    Forward-fills a sparse (irregularly-dated), already date-indexed
    frame onto `full_index`, capping how many days a value can carry
    before reverting to NaN. Adds `stale_col` = days since the last
    real observation (NaN once beyond the cap). See module docstring.
    """
    sparse = sparse[~sparse.index.duplicated(keep="last")].sort_index()
    real_dates = pd.Series(sparse.index, index=sparse.index)
    reindexed = sparse.reindex(full_index)
    last_real = real_dates.reindex(full_index).ffill()
    stale_days = (pd.Series(full_index, index=full_index) - last_real).dt.days

    filled = reindexed.ffill()
    too_stale = stale_days.isna() | (stale_days > max_gap_days)
    filled.loc[too_stale, :] = float("nan")
    filled[stale_col] = stale_days.where(~too_stale)
    return filled


def load_trends_spliced() -> pd.DataFrame:
    """
    Sparse (native-cadence) combined trends series: live weekly for
    any date it covers, historical monthly only before the live
    file's start. NOT yet forward-filled — caller does that.
    """
    monthly = pd.read_csv(TRENDS_MONTHLY_PATH)
    monthly["month"] = pd.to_datetime(monthly["month"])
    monthly = monthly.set_index("month")

    weekly = pd.read_csv(TRENDS_WEEKLY_PATH)
    weekly["week_ending"] = pd.to_datetime(weekly["week_ending"])
    weekly = weekly.set_index("week_ending")

    live_start = weekly.index.min()
    monthly_pre_live = monthly[monthly.index < live_start]

    spliced = pd.concat([monthly_pre_live, weekly], axis=0).sort_index()
    spliced.index.name = "date"
    return spliced


def load_news_reconciled() -> pd.DataFrame:
    df = pd.read_csv(NEWS_RECONCILED_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def load_daily_item_source(name: str, prefix: str) -> pd.DataFrame:
    path = FEATURES_DIR / f"{name}_daily.csv"
    if not path.exists():
        log.warning("%s not found — run features/daily_aggregates.py first.", path)
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return df
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df = df.set_index("snapshot_date").sort_index()
    df.index.name = "date"
    return df.add_prefix(prefix)


def add_derived_features(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    derived = {}
    for col in columns:
        if col not in df.columns:
            log.warning("Key derived-feature column '%s' not in matrix, skipping.", col)
            continue
        s = df[col]
        for lag in LAG_DAYS:
            derived[f"{col}_lag{lag}"] = s.shift(lag)
        for period in DELTA_DAYS:
            derived[f"{col}_delta{period}"] = s.diff(period)
        for window in ROLLING_WINDOWS:
            derived[f"{col}_rollmean{window}"] = s.rolling(window, min_periods=max(2, window // 3)).mean()
        roll_mean = s.rolling(SPIKE_WINDOW, min_periods=SPIKE_MIN_PERIODS).mean()
        roll_std = s.rolling(SPIKE_WINDOW, min_periods=SPIKE_MIN_PERIODS).std()
        z = (s - roll_mean) / roll_std.replace(0, float("nan"))
        derived[f"{col}_spike_flag"] = (z.abs() > SPIKE_Z_THRESHOLD).astype("Int64")
    return pd.concat([df, pd.DataFrame(derived, index=df.index)], axis=1)


def build_feature_matrix() -> pd.DataFrame:
    spotify_daily = aggregate_spotify_daily()
    trends_sparse = load_trends_spliced()
    news_all = load_news_reconciled()

    # THE MATRIX SPANS EVERY SOURCE, NOT JUST SPOTIFY.
    # This used to be `date_range(spotify.min(), spotify.max())`, which
    # silently made Spotify's first snapshot the start of all history —
    # discarding years of mood-proxy and news coverage that already
    # existed on disk, for a source that is not this project's thesis and
    # covers under half the weeks the others do (it also has a permanent
    # ~20-month hole). With the mood proxies stitched back to 2013 and
    # GDELT tone available from 2015, that single line was costing more
    # usable history than every backfill has added.
    #
    # Rows outside a given source's own coverage are simply NaN for that
    # source's columns — which is already true everywhere else in this
    # matrix and is what the model is expected to handle. Nothing is
    # fabricated to fill the wider span.
    starts = [f.index.min() for f in (spotify_daily, trends_sparse, news_all) if not f.empty]
    ends = [f.index.max() for f in (spotify_daily, trends_sparse, news_all) if not f.empty]
    full_index = pd.date_range(min(starts), max(ends), freq="D")
    log.info(
        "Matrix span %s to %s (%d days) — from spotify=%s, trends=%s, news=%s",
        full_index.min().date(), full_index.max().date(), len(full_index),
        spotify_daily.index.min().date() if not spotify_daily.empty else "-",
        trends_sparse.index.min().date() if not trends_sparse.empty else "-",
        news_all.index.min().date() if not news_all.empty else "-",
    )
    spotify_daily = spotify_daily.reindex(full_index)

    trends_filled = _ffill_with_cap(
        trends_sparse, full_index, MOOD_PROXY_MAX_GAP_DAYS, "trends_stale_days"
    )

    news = news_all.reindex(full_index)
    gdelt_part = news[[c for c in GDELT_COLUMNS if c in news.columns]]
    vader_sparse = news[[c for c in VADER_COLUMNS if c in news.columns]].dropna(how="all")
    vader_filled = _ffill_with_cap(
        vader_sparse, full_index, DAILY_ITEM_MAX_GAP_DAYS, "vader_stale_days"
    )
    # Already daily (each weekly value broadcast across its own 7 days by
    # news_reconcile.py) — taken as-is, deliberately not forward-filled.
    vader_hist_part = news[[c for c in VADER_HIST_COLUMNS if c in news.columns]]

    daily_item_frames = []
    for name, prefix in DAILY_ITEM_SOURCES:
        sparse = load_daily_item_source(name, prefix)
        if sparse.empty:
            continue
        filled = _ffill_with_cap(
            sparse, full_index, DAILY_ITEM_MAX_GAP_DAYS, f"{prefix}stale_days"
        )
        daily_item_frames.append(filled)

    matrix = pd.concat(
        [spotify_daily, trends_filled, gdelt_part, vader_filled, vader_hist_part,
         *daily_item_frames],
        axis=1,
    )
    matrix.index.name = "date"

    matrix = add_derived_features(matrix, KEY_DERIVED_COLUMNS)
    return matrix


def save_to_csv(df: pd.DataFrame, output_dir: str | Path = DATA_DIR) -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "feature_matrix.csv"
    out_df = df.reset_index()
    out_df["date"] = pd.to_datetime(out_df["date"]).dt.date.astype(str)
    out_df.to_csv(out_path, index=False, float_format="%.4f")
    return out_path


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    matrix = build_feature_matrix()
    out_path = save_to_csv(matrix)
    log.info(
        "Saved %d rows x %d columns to %s (%s to %s)",
        len(matrix),
        len(matrix.columns),
        out_path,
        matrix.index.min().date(),
        matrix.index.max().date(),
    )


if __name__ == "__main__":
    main()
