"""
Regime Features: Weekly Mood-Signal Matrix for Regime Clustering
--------------------------------------------------------------------

>>> SUPERSEDED — THIS MODULE HAS NOT BEEN MIGRATED YET <<<
  Everything below describes the project's ORIGINAL unsupervised
  design: KMeans clusters weekly mood signals into regimes, and an
  XGBoost classifier is trained to reproduce those cluster labels.
  The project has since moved to a supervised design in which the
  ground truth is the REALIZED ASSET-PRICE regime of the following
  week (see labels/ — labels/build_regime_labels.py produces
  data/regime_labels_weekly.csv).

  This module still reads only data/feature_matrix.csv and has no
  knowledge of the label file. It runs, but it answers the old
  question. The rewrite drops KMeans/silhouette entirely and trains
  directly against the realized-price labels; until then, treat any
  output from here as legacy.

Shared feature selection/loading for regime_train.py and
regime_predict.py — kept in one place so training and inference can
never silently drift onto different column sets (see model docstrings
for why that matters here).

READ THIS FIRST:
  - THE SPOTIFY EXCLUSION BELOW IS OBSOLETE UNDER THE NEW DESIGN.
    `chart_turnover`, `energy_mean` etc. are excluded here because
    clustering mood signals and then checking the clusters against
    chart behaviour would have been circular. With an asset-price
    label that circularity is gone: chart columns become legitimate
    FEATURES, and the project's original question finally gets tested
    as a prediction rather than a correlation. Add them when this
    module is rewritten — noting Spotify covers well under half the
    weeks the other features do.
  - CLUSTER_COLUMNS (used to FIT the KMeans regimes) is restricted to
    columns from data/feature_matrix.csv that are ~fully populated
    (only the single expected rolling-window warmup week is NaN) —
    the 7 sentiment_proxies_source.py composite/index groups that are
    in the live weekly collection's scope. KMeans needs a complete
    matrix (no NaN), and these are the only mood columns with enough
    real history to cluster on meaningfully right now. NOTE (2026-08-12):
    social_engagement_index, social_withdrawal_ratio,
    relationship_stress_index, family_planning_confidence and
    family_confidence_ratio were previously excluded here as "100%
    NaN / not in the live file's scope." That diagnosis was wrong —
    they were being lost by sentiment_proxies_source.py's
    overwrite-on-every-run writer, which is now fixed; all 5 are
    fully populated and SHOULD be added to the column lists when this
    module is rewritten for the supervised label. Still excluded:
    every per-item daily aggregate (finance_/trend_topic_/youtube_/
    social_/vader_*) and gdelt_avg_tone — all >99% NaN as of this
    writing since live collection for those only just started (or,
    for gdelt_avg_tone, has real multi-year gaps). See README's
    Known Caveats for current null rates.
  - CLASSIFIER_COLUMNS (used to TRAIN the XGBoost regime classifier)
    = CLUSTER_COLUMNS + gdelt_avg_tone/gdelt_volume_pct. XGBoost
    handles missing values natively (it learns a default split
    direction for NaN per node, no imputation needed), so it's safe
    to hand it a partially-missing-but-informative column that KMeans
    couldn't use directly. As more of the sparse live sources
    (finance/trends-topics/youtube/social/vader-news) accumulate real
    history, add them here first (classifier only) before ever adding
    them to CLUSTER_COLUMNS (which needs near-complete coverage).
  - CADENCE: data/feature_matrix.csv is daily (forward-filled from
    each source's native cadence — see build_feature_matrix.py).
    Regimes are fit at WEEKLY resolution instead — clustering on the
    daily forward-filled series would just repeat each week's value
    ~7x, biasing KMeans centroids/silhouette scores toward whatever
    happens to have a long stable run, without adding real
    information (a forward-filled value doesn't represent 7
    independent observations). `load_weekly_mood_matrix()` takes one
    row per ISO calendar week (the week's last available date).
  - NaN HANDLING FOR CLUSTERING: the ~0.26% NaN remaining in
    CLUSTER_COLUMNS (the single rolling-window warmup week) is
    median-imputed — negligible in volume, and these columns are
    already z-scored/composite indices centered near 0, so a median
    fill doesn't meaningfully distort any cluster.

Setup:
    pip install pandas   (already a dependency)
    Run features/build_feature_matrix.py first.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

FEATURE_MATRIX_PATH = Path("data") / "feature_matrix.csv"

CLUSTER_COLUMNS = [
    "fat_craving_index",
    "sugar_craving_index",
    "fat_sugar_ratio",
    "safety_index",
    "speculation_index",
    "fear_greed_ratio",
    "asset_spectrum_zscore",
    "escapism_index",
    "dating_app_index",
    "wellness_investment_index",
    "wedding_confidence_index",
    "frugal_fitness_index",
    "fitness_retrenchment_ratio",
    "desperation_composite",
    "future_commitment_composite",
    "escapism_composite",
    "overall_confidence_index",
]

CLASSIFIER_COLUMNS = CLUSTER_COLUMNS + ["gdelt_avg_tone", "gdelt_volume_pct"]


def load_weekly_mood_matrix() -> pd.DataFrame:
    """
    Loads data/feature_matrix.csv, keeps only CLASSIFIER_COLUMNS (the
    superset), and resamples to one row per ISO week (last available
    day in that week — see module docstring on why not daily).
    Index is the week's last date, named 'week_ending'.
    """
    df = pd.read_csv(FEATURE_MATRIX_PATH, parse_dates=["date"])
    df = df.set_index("date").sort_index()
    weekly = df[CLASSIFIER_COLUMNS].resample("W").last()
    weekly.index.name = "week_ending"
    return weekly


def latest_feature_row() -> pd.Series:
    """The single most recent week's CLASSIFIER_COLUMNS row — what
    regime_predict.py runs inference on for 'the current state of the
    world.'"""
    weekly = load_weekly_mood_matrix()
    return weekly.iloc[-1]
