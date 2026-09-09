"""
Regime Features: Weekly Feature Matrix + Labels for Supervised Training
------------------------------------------------------------------------------

Shared loading/column-selection for regime_train.py and
regime_predict.py, kept in one place so training and inference can
never silently drift onto different columns.

WHAT CHANGED FROM v1: this module used to serve an UNSUPERVISED design
(KMeans clustered mood signals; an XGBoost classifier was then trained
to reproduce its own cluster labels). There was no external ground
truth — "regime" was whatever the clustering happened to find. The
project now has real labels: labels/ derives a regime for each week
from the REALIZED asset-price behaviour of the FOLLOWING week
(data/regime_labels_weekly.csv). So the task is now ordinary supervised
classification, KMeans is gone, and the interesting question changed
from "did the classifier reproduce the clusters" to "can alternative
data predict what markets did next."

>>> READ THIS FIRST — THE PREDICTIVE CLAIM LIVES IN THE JOIN <<<
  Features for week t come from data/feature_matrix.csv, which is built
  ONLY from alternative data (see features/ and labels/__init__.py).
  The label joined to week t was computed in
  labels/build_regime_labels.py from market returns over (t, t+1w] —
  i.e. it describes a week that had not happened yet when those
  features were observable.

  Nothing price-derived may enter the feature side. If it did, the
  model would be partly predicting price from price and any accuracy it
  reported would be meaningless. That is why labels/ is a separate
  package and why the join happens here, at the last possible moment,
  rather than in the matrix itself.

READ THIS FIRST (column selection):
  - COLUMNS ARE CHOSEN BY SOURCE GROUP, THEN FILTERED BY COVERAGE.
    Candidate groups are the mood proxies, the BigQuery GDELT news
    tone, the legacy DOC-API tone, and the Spotify chart aggregates.
    Deliberately EXCLUDED: the live per-item daily sources
    (finance_/youtube_/trend_topic_) and the live/historical VADER news
    columns. Measured 2026-08-13 over the 621 labelled weeks, those
    carry 0.3%, 0.5% and 2.9% coverage respectively — a column that is
    ~99.7% missing cannot support a split that generalises, and only
    invites the model to memorise the handful of weeks it does cover.
    They are not gone forever: `live_daily` grows one week per week, and
    the VADER backfill is still filling in. Re-check
    MIN_COVERAGE_FRACTION as they accumulate.
  - NaN IS KEPT, NOT IMPUTED, AND ROWS ARE NOT DROPPED FOR IT. XGBoost
    learns a default split direction per node for missing values, so a
    partially-covered column is usable as-is. This matters a lot here:
    requiring complete rows across mood + news + Spotify would cut the
    usable sample from 621 weeks to ~456. Keeping NaN means the Spotify
    chart features (~60% coverage) contribute where they exist and cost
    nothing where they do not.
  - THE RESOLVED COLUMN LIST IS AN ARTIFACT, NOT A CONSTANT. Because
    selection depends on measured coverage, the list can change as data
    accumulates. regime_train.py writes exactly what it used to
    model/artifacts/feature_columns.json and regime_predict.py reads it
    back, so inference can never run on a different or reordered set
    than training — a silent version of which would produce plausible,
    wrong predictions.
  - WEEKLY, NOT DAILY. feature_matrix.csv is daily and forward-filled
    from each source's native cadence, so a daily model would see the
    same weekly value repeated ~7x and mistake it for 7 independent
    observations. Resampled to one row per ISO week (the week's last
    available value) to match the labels' cadence.

Setup:
    Run features/build_feature_matrix.py and
    labels/build_regime_labels.py first.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from .paths import DATA_DIR

log = logging.getLogger(__name__)

FEATURE_MATRIX_PATH = DATA_DIR / "feature_matrix.csv"
LABELS_PATH = DATA_DIR / "regime_labels_weekly.csv"

LABEL_COLUMN = "regime"

# A candidate column must be non-null for at least this fraction of
# labelled weeks. See the docstring on why the near-empty live sources
# are excluded rather than trusted to XGBoost's NaN handling.
MIN_COVERAGE_FRACTION = 0.40

# Suffixes build_feature_matrix.py appends when it derives lag/delta/
# rolling/spike variants of a column.
DERIVED_SUFFIXES = ("_lag1", "_lag7", "_lag30", "_delta1", "_delta7",
                    "_rollmean7", "_rollmean30", "_spike_flag")

# Prefixes of source groups allowed into the feature set.
INCLUDED_PREFIXES = (
    "gdelt_bq_",
    "gdelt_avg_tone",
    "gdelt_volume_pct",
)

# Explicit chart-side columns. NOT excluded any more: under the old
# unsupervised design these were held out because clustering mood
# signals and then checking the clusters against chart behaviour would
# have been circular. With an asset-price label that circularity is
# gone, so the project's original question — does what people stream
# carry signal about what markets do — finally gets tested as a
# prediction rather than a correlation.
CHART_COLUMN_STEMS = (
    "energy_mean", "valence_mean", "danceability_mean", "loudness_mean",
    "popularity_mean", "chart_turnover", "streams_sum", "explicit_share",
    "days_on_chart_mean", "peak_rank_mean", "track_count",
)

# Everything from sentiment_proxies_source.py's baskets.
MOOD_PROXY_STEMS = (
    "fat_craving_index", "sugar_craving_index", "fat_sugar_ratio",
    "safety_index", "speculation_index", "fear_greed_ratio",
    "asset_spectrum_zscore", "escapism_index", "dating_app_index",
    "social_engagement_index", "social_withdrawal_ratio",
    "relationship_stress_index", "family_planning_confidence",
    "family_confidence_ratio", "wedding_confidence_index",
    "wellness_investment_index", "frugal_fitness_index",
    "fitness_retrenchment_ratio", "desperation_composite",
    "future_commitment_composite", "escapism_composite",
    "overall_confidence_index",
)

# Columns that must never be treated as features.
EXCLUDED_EXACT = {"trends_stale_days", "vader_stale_days", "finance_stale_days",
                  "trend_topic_stale_days", "youtube_stale_days"}
EXCLUDED_PREFIXES = ("vader_", "finance_", "youtube_", "trend_topic_", "social_daily")


def _is_candidate(column: str) -> bool:
    if column in EXCLUDED_EXACT:
        return False
    if any(column.startswith(p) for p in EXCLUDED_PREFIXES):
        # social_withdrawal_ratio / social_engagement_index are Google
        # Trends baskets, not the removed Reddit source — keep them.
        if not column.startswith(("social_engagement", "social_withdrawal")):
            return False
    if column.startswith(INCLUDED_PREFIXES):
        return True
    stem = column
    for suffix in DERIVED_SUFFIXES:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem in MOOD_PROXY_STEMS or stem in CHART_COLUMN_STEMS


def load_weekly_features() -> pd.DataFrame:
    """feature_matrix.csv resampled to one row per ISO week."""
    if not FEATURE_MATRIX_PATH.exists():
        raise SystemExit(
            f"{FEATURE_MATRIX_PATH} not found — run "
            "`python -m features.build_feature_matrix` first."
        )
    frame = pd.read_csv(FEATURE_MATRIX_PATH, parse_dates=["date"]).set_index("date")
    weekly = frame.sort_index().resample("W").last()
    weekly.index.name = "week_ending"
    return weekly


def load_labels() -> pd.Series:
    if not LABELS_PATH.exists():
        raise SystemExit(
            f"{LABELS_PATH} not found — run "
            "`python -m labels.build_regime_labels` first."
        )
    labels = pd.read_csv(LABELS_PATH, parse_dates=["week_ending"]).set_index("week_ending")
    return labels[LABEL_COLUMN].dropna()


def is_derived(column: str) -> bool:
    return column.endswith(DERIVED_SUFFIXES)


def select_feature_columns(
    weekly: pd.DataFrame, labelled_index: pd.Index, include_derived: bool = False
) -> list[str]:
    """
    Candidate columns meeting MIN_COVERAGE_FRACTION over labelled weeks.

    DERIVED VARIANTS ARE EXCLUDED BY DEFAULT. build_feature_matrix.py
    generates up to 8 lag/delta/rolling/spike variants per key column,
    which inflated the feature set to 148 against 496 training weeks —
    about 3.3 rows per feature. Measured 2026-08-13, that let XGBoost
    fit perfectly RANDOMISED labels (train macro-F1 1.000 on shuffled
    targets), i.e. the capacity was sufficient to memorise pure noise.
    Cutting to raw columns only gives ~35 features and a far more
    defensible ratio.

    Note this is NOT redundant with using fewer/shallower trees: even
    250 trees at depth 2 allow ~750 splits against 148 candidates, so
    tree count alone still touched 120 of them. Explicit reduction is
    what actually constrains the search — and it matters because
    XGBoost selects on TRAINING gain, so with many candidates and few
    rows it preferentially finds features that fit by chance.
    """
    candidates = [c for c in weekly.columns if _is_candidate(c)]
    if not include_derived:
        candidates = [c for c in candidates if not is_derived(c)]
    covered = weekly.loc[labelled_index, candidates].notna().mean()
    selected = sorted(covered[covered >= MIN_COVERAGE_FRACTION].index)
    dropped = sorted(set(candidates) - set(selected))
    log.info(
        "Selected %d of %d candidate columns (coverage >= %.0f%%); dropped %d",
        len(selected), len(candidates), 100 * MIN_COVERAGE_FRACTION, len(dropped),
    )
    if dropped:
        log.debug("Dropped for low coverage: %s", dropped)
    return selected


def load_training_data(include_derived: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """
    (X, y) aligned on week_ending, ordered oldest-first.

    Rows are kept whenever a LABEL exists and at least one feature is
    present — NaN features are left for XGBoost to handle rather than
    dropped, which is what keeps the sample at ~621 weeks instead of
    ~456 (see docstring).
    """
    weekly = load_weekly_features()
    labels = load_labels()
    shared = weekly.index.intersection(labels.index)
    if shared.empty:
        raise SystemExit("Features and labels share no weeks — check both files.")

    columns = select_feature_columns(weekly, shared, include_derived)
    X = weekly.loc[shared, columns].sort_index()
    y = labels.loc[shared].sort_index()

    usable = X.notna().any(axis=1)
    X, y = X[usable], y[usable]
    log.info(
        "Training data: %d weeks (%s to %s), %d features, %d classes",
        len(X), X.index.min().date(), X.index.max().date(),
        X.shape[1], y.nunique(),
    )
    return X, y


def load_axis_data(
    axis: str,
    include_derived: bool = False,
    low_quantile: float = 0.40,
    high_quantile: float = 0.60,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    (X, y) for ONE axis as a BALANCED BINARY problem: 'high' vs 'low'.

    Buckets are computed HERE from the continuous {axis}_score column
    rather than read from the pre-computed *_bucket columns, so the
    cut-points can be varied without regenerating the label file. The
    defaults (40/60) reproduce labels/build_regime_labels.py exactly.

    WHY THE CUT-POINTS MATTER: at 40/60 the two classes are adjacent —
    a week at the 39th percentile and one at the 61st are labelled
    opposite despite being nearly identical in market terms, which is
    close to unlearnable by construction. Tightening to e.g. 20/80
    compares genuine extremes, asking a sharper question of the
    features at the cost of sample size (each 10 points of tightening
    removes ~20% of weeks). Sweeping the threshold is therefore a real
    experiment, not tuning: if the features carry signal only in the
    tails, discrimination should rise as the classes separate.

    Weeks between the cut-points are DROPPED, never folded into a
    class — the label definition itself declines to call them, so
    asking the model to is asking it to learn noise.

    Thresholds are full-sample quantiles, consistent with
    build_regime_labels.py's deliberate (and documented) use of ex-post
    thresholds for the label taxonomy.
    """
    column = f"{axis}_score"
    labels_frame = pd.read_csv(LABELS_PATH, parse_dates=["week_ending"]).set_index("week_ending")
    if column not in labels_frame.columns:
        raise SystemExit(f"{column} not in {LABELS_PATH}")

    scores = labels_frame[column].dropna()
    low_cut, high_cut = scores.quantile(low_quantile), scores.quantile(high_quantile)
    buckets = pd.Series(
        np.where(scores < low_cut, "low", np.where(scores > high_cut, "high", "mid")),
        index=scores.index,
    )
    decisive = buckets[buckets != "mid"]

    weekly = load_weekly_features()
    shared = weekly.index.intersection(decisive.index)
    columns = select_feature_columns(weekly, shared, include_derived)
    X = weekly.loc[shared, columns].sort_index()
    y = decisive.loc[shared].sort_index()

    usable = X.notna().any(axis=1)
    X, y = X[usable], y[usable]
    log.info(
        "%s axis @ %.0f/%.0f: %d weeks (%s to %s), %d features, balance %s",
        axis, 100 * low_quantile, 100 * high_quantile, len(X),
        X.index.min().date(), X.index.max().date(), X.shape[1], dict(y.value_counts()),
    )
    return X, y


def latest_feature_row(columns: list[str]) -> pd.Series:
    """Most recent week's features, restricted/ordered to `columns` —
    what regime_predict.py scores for 'the current state of the world'."""
    weekly = load_weekly_features()
    for column in columns:
        if column not in weekly.columns:
            weekly[column] = pd.NA
    return weekly[columns].iloc[-1]


# --------------------------------------------------------------------------
# Regime-SHIFT formulation (Experiment 5)
# --------------------------------------------------------------------------
# Everything above asks "what regime is next week?". The block below asks
# "does next week BREAK from this one?", and lets the previous week's
# realized state be given to the model explicitly as an input.
#
# >>> WHY THIS DOES NOT VIOLATE THE FEATURE/LABEL BOUNDARY <<<
#   The boundary exists to stop the model predicting price from
#   contemporaneous-or-future price. The state inputs here are strictly
#   PAST: the label for week t is computed from returns over (t, t+1w],
#   so the label for week t-1 covers (t-1, t] and is fully realized by
#   the moment week t's features are observable. Nothing here is known
#   only in hindsight.
#
#   It IS, however, price-derived, so it deliberately does not live in
#   features/ and is never written into feature_matrix.csv. It enters
#   only here, only for this experiment, and every column is prefixed
#   STATE_PREFIX so it is impossible to mistake for alternative data in
#   a feature-importance table. shift_probe.py always runs the
#   state-only ablation alongside, because the ONLY defensible claim is
#   the increment of (state + alt) over (state alone).
#
# >>> WHY THE TARGET IS A CONTINUOUS-SCORE MOVE, NOT A BUCKET CROSSING <<<
#   A bucket crossing is dominated by weeks parked near the quantile
#   cut, where crossing is a rounding decision rather than a regime
#   break. Measured 2026-08-13 the separation is real but modest —
#   median |delta score| is 0.946 on crossing weeks vs 0.305 on
#   non-crossing — so thresholding |delta score| directly isolates
#   actual breaks and keeps every week in the sample.
#
# >>> THE AUTOCORRELATION THIS IS DESIGNED TO CONTROL FOR <<<
#   Measured 2026-08-13 over 621 labelled weeks:
#       confidence_score  autocorr(1) = 0.097   (≈ white noise)
#       control_score     autocorr(1) = 0.487   (genuine memory)
#   Control has looked like the more predictable axis in every
#   experiment so far. That may be nothing to do with consumer mood:
#   many alt features are rolling means and trends, so an alt-only
#   model can rediscover control's own autocorrelation indirectly. If
#   control's edge disappears once persistence is handed over for free,
#   the earlier result was autocorrelation leakage.

STATE_PREFIX = "state_"

SHIFT_TARGETS = ("level", "shift", "direction")
FEATURE_SETS = ("state", "alt", "both")


def _axis_scores(axis: str) -> pd.Series:
    column = f"{axis}_score"
    frame = pd.read_csv(LABELS_PATH, parse_dates=["week_ending"]).set_index("week_ending")
    if column not in frame.columns:
        raise SystemExit(f"{column} not in {LABELS_PATH}")
    return frame[column].dropna().sort_index()


def build_state_features(
    scores: pd.Series, low_quantile: float = 0.40, high_quantile: float = 0.60
) -> pd.DataFrame:
    """
    Realized state as of the PREVIOUS week — the model's persistence term.

    Every column is lagged at least once, so all of it is observable at
    prediction time (see the boundary note above). Ordinal bucket coding
    (low=0, mid=1, high=2) rather than one-hot: the axis is ordered, and
    ordinal lets a depth-2 tree separate 'extreme' from 'middle' in one
    split instead of two.
    """
    previous = scores.shift(1)
    low_cut, high_cut = scores.quantile(low_quantile), scores.quantile(high_quantile)
    bucket = np.where(previous < low_cut, 0, np.where(previous > high_cut, 2, 1)).astype(float)
    bucket[previous.isna().values] = np.nan
    return pd.DataFrame(
        {
            f"{STATE_PREFIX}prev_score": previous,
            f"{STATE_PREFIX}prev_bucket": bucket,
            f"{STATE_PREFIX}prev_delta": previous.diff(),
            f"{STATE_PREFIX}prev_abs_delta": previous.diff().abs(),
        },
        index=scores.index,
    )


def build_shift_target(
    scores: pd.Series,
    target: str,
    shift_quantile: float = 0.50,
    low_quantile: float = 0.40,
    high_quantile: float = 0.60,
) -> pd.Series:
    """
    Binary target over the axis score. All three are strictly forward-looking.

      level     — 'high' vs 'low' bucket of THIS week's score, middle
                  band dropped. Reproduces the Experiment 3 task so the
                  state ablation is directly comparable to it.
      shift     — 'shift' vs 'quiet': |score_t - score_{t-1}| above the
                  shift_quantile of its own distribution. The regime-break
                  detector. Balanced by construction at 0.50.
      direction — 'up' vs 'down': sign of score_t - score_{t-1}. Beware
                  that mean reversion makes this partly predictable from
                  the level alone, which is exactly what the state-only
                  ablation is there to measure.
    """
    if target == "level":
        low_cut, high_cut = scores.quantile(low_quantile), scores.quantile(high_quantile)
        buckets = pd.Series(
            np.where(scores < low_cut, "low", np.where(scores > high_cut, "high", "mid")),
            index=scores.index,
        )
        return buckets[buckets != "mid"]
    if target == "shift":
        magnitude = scores.diff().abs()
        cut = magnitude.quantile(shift_quantile)
        return pd.Series(
            np.where(magnitude > cut, "shift", "quiet"), index=scores.index
        )[magnitude.notna()]
    if target == "direction":
        change = scores.diff()
        signed = pd.Series(np.where(change > 0, "up", "down"), index=scores.index)
        return signed[change.notna() & (change != 0)]
    raise SystemExit(f"unknown target {target!r} — expected one of {SHIFT_TARGETS}")


def load_shift_data(
    axis: str,
    target: str,
    feature_set: str,
    include_derived: bool = False,
    shift_quantile: float = 0.50,
    low_quantile: float = 0.40,
    high_quantile: float = 0.60,
) -> tuple[pd.DataFrame, pd.Series]:
    """(X, y) for one (axis, target, feature_set) cell of the ablation."""
    if feature_set not in FEATURE_SETS:
        raise SystemExit(f"unknown feature_set {feature_set!r} — expected {FEATURE_SETS}")

    scores = _axis_scores(axis)
    y = build_shift_target(scores, target, shift_quantile, low_quantile, high_quantile)
    state = build_state_features(scores, low_quantile, high_quantile)

    weekly = load_weekly_features()
    shared = weekly.index.intersection(y.index)
    if shared.empty:
        raise SystemExit("Features and labels share no weeks — check both files.")

    frames = []
    if feature_set in ("alt", "both"):
        columns = select_feature_columns(weekly, shared, include_derived)
        frames.append(weekly.loc[shared, columns])
    if feature_set in ("state", "both"):
        frames.append(state.loc[shared])

    X = pd.concat(frames, axis=1).sort_index()
    y = y.loc[shared].sort_index()

    # Drop rows with no usable input at all. For the state sets that
    # removes the first week (nothing precedes it); for alt it removes
    # weeks where every alternative column is missing.
    usable = X.notna().any(axis=1)
    if feature_set in ("state", "both"):
        usable &= X[f"{STATE_PREFIX}prev_score"].notna()
    X, y = X[usable], y[usable]

    log.info(
        "%s/%s/%s: %d weeks (%s to %s), %d features, balance %s",
        axis, target, feature_set, len(X),
        X.index.min().date(), X.index.max().date(), X.shape[1], dict(y.value_counts()),
    )
    return X, y
