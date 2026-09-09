"""
Sentiment Proxies Source: Behavioral/Economic Mood Indices via Google Trends
------------------------------------------------------------------------------

Tracks FIXED baskets of hand-picked keywords over a rolling 5-year
window via pytrends' build_payload()/interest_over_time() (confirmed
live and working, July 2026 — unlike trending_searches()/
today_searches()/realtime_trending_searches(), which are dead; see
trends_source.py's docstring for that distinction), and derives
z-scored composite indices meant to proxy consumer mood / economic
confidence. Based on "Behavioral Proxy Features — Implementation
Context" (research doc, July 2026).

This is DIFFERENT from trends_source.py, and intentionally coexists
with it as a separate source:
  - trends_source.py:             "what's generically trending right
                                    now" (no fixed keywords, daily
                                    snapshot)
  - sentiment_proxies_source.py:  "how is search interest in THESE
                                    specific psychology-motivated
                                    keywords trending over years"
                                    (fixed baskets, multi-year weekly
                                    time series)

ALL 7 feature groups from the source document are implemented:
  1. Fat vs. Sugar Craving Index          (stress vs. optimism, via diet)
  2. Asset Class Fear-Greed Spectrum      (risk appetite)
  3. Binge-Watching Escapism Index        (stress coping)
  4. Dating App Social Isolation Index    (loneliness/burnout)
  5. Divorce and Birth Rate Confidence    (family-formation confidence)
  6. Wedding Industry Confidence Index    (future financial confidence)
  7. Fitness Spending Shift Index         (discretionary spending)
...plus 4 cross-feature composites (desperation, future-commitment,
escapism, overall-confidence) that combine them. (A 5th,
"fear_greed_composite", was removed — it was a duplicate of the
fear-greed group's own asset_spectrum_zscore column, not a distinct
signal; use asset_spectrum_zscore directly.)

Each feature group is a short `fetch_<name>_indices()` function built
on two shared primitives: `fetch_and_zscore_baskets()` (fetch every
basket's keywords, z-score each individually, pool into one wide
DataFrame) and `basket_mean()` (average specific keywords' z-scores
together, regardless of which basket they came from). Adding an 8th
feature group later means adding one basket dict + one short function
following the same pattern — no changes needed to the shared machinery.

READ THIS FIRST:
  - DATE RANGE: uses a rolling 5-year window ("today minus 5 years" to
    today), NOT the fixed 2020-01-01 start the source document
    originally specified. CONFIRMED LIVE: Google Trends silently
    changes the granularity of what it returns based on the requested
    range — real weekly data for ranges up to ~5 years, but MONTHLY
    (not weekly) beyond that. A fixed 2020-01-01 start is now (2026) a
    ~6.5-year range, which returns only ~79 monthly points — the
    z-score logic below assumes real weekly granularity and would
    silently produce coarse, misleading results on monthly data
    instead. A rolling 5-year window keeps native weekly granularity
    from a single API call per basket, at the cost of not covering the
    2020-2021 pandemic period once that falls outside the window
    (partially true already; fully true by ~2027). If exact
    2020-01-01 alignment with the Michigan Consumer Sentiment series
    becomes necessary later, the fix is to stitch two overlapping
    <=5-year windows together (rescaling one using the overlap as an
    anchor) rather than requesting the full range directly.
  - Google Trends normalizes 0-100 relative to the keyword SET in a
    single request. Each basket is fetched in its OWN build_payload()
    call — baskets are never mixed into one request — so raw values
    are only comparable within a basket's own history, not directly to
    another basket. This is exactly why every keyword gets z-scored
    (relative to ITS OWN rolling mean/std) before being combined into
    an index/ratio — z-scoring puts otherwise-incomparable series onto
    a common "how unusual is this vs. its own recent history" scale.
  - pytrends caps build_payload() at 5 keywords per call. Every basket
    below is sized at or under that limit (asserted at import time).
  - Weekly data means the source document's "90-day rolling z-score"
    is really a ~13-WEEK rolling window here, not a 90-row window —
    computed accordingly (ROLLING_WINDOW_WEEKS=13, MIN_PERIODS_WEEKS=4,
    i.e. ~90 days / ~30 days translated into weekly units).
  - The first ~4 weeks of any keyword's history will have NaN
    z-scores (not enough trailing history yet for a meaningful rolling
    mean/std) — expected, not a bug. NaNs propagate into NaN
    indices/ratios/composites for that same window.
  - Every feature group is fetched via a SEPARATE set of pytrends calls
    (15 baskets total across all 7 groups). If one group's baskets all
    fail, its columns are simply absent from the combined DataFrame —
    composites that reference a missing column average over whatever
    IS available rather than raising (see `safe_mean` in
    fetch_all_sentiment_proxies()).
  - No API key needed, but pytrends IS rate-limited — 1.5s sleep
    between basket requests, one retry with backoff on failure. 15
    baskets end to end takes roughly 30-40s.

Output: unlike the other *_source.py modules (one dated CSV snapshot
per day), this produces ONE ongoing weekly time-series CSV that's
rewritten in full each run (data/sentiment_proxies_weekly.csv) — a new
row appears each week the window advances, not each day this script
runs. This is meant to eventually join with the Spotify chart / other
sources in this project by week — `week_ending` uses the same ISO date
format as the rest of this project's output.

Setup:
    pip install pytrends pandas

    Run standalone: python -m dataCollection.daily.sentiment_proxies_source   (from
    "Data Pipelining/")
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from pathlib import Path

import pandas as pd
from ..paths import DATA_DIR

log = logging.getLogger(__name__)

ROLLING_WINDOW_YEARS = 5
BASKET_REQUEST_DELAY_SECONDS = 1.5
MAX_KEYWORDS_PER_BASKET = 5

# ~90 days / ~30 days translated into weekly units, since our 5-year
# query window comes back as weekly (not daily) granularity.
ROLLING_WINDOW_WEEKS = 13
MIN_PERIODS_WEEKS = 4

# ---------------------------------------------------------------------------
# Keyword baskets, one dict per feature group. Psychology/citations are
# condensed from the source document — see that doc for full references.
# ---------------------------------------------------------------------------

# 1. Fat vs. Sugar Craving Index — stress elevates cortisol, which drives
# cravings for energy-dense fatty foods; sugar intake correlates with
# long-term mood decline (Whitehall II study, Scientific Reports 2017).
FAT_SUGAR_BASKETS = {
    "fat": ["ice cream", "burger", "fried chicken", "pizza delivery", "cheesecake"],
    "sugar": ["frozen yogurt", "smoothie", "fruit bowl", "sorbet", "low fat ice cream"],
}

# 2. Asset Class Fear-Greed Spectrum — sadness/fear induce risk aversion
# for low-to-medium financial stakes ("In the Mood for Risk?", Erasmus
# University, 2012); search interest is expected to shift from
# speculative to safe-haven assets as consumer mood deteriorates.
FEAR_GREED_BASKETS = {
    "safety": ["gold price", "treasury bonds", "savings account", "CD rates"],
    "stability": ["real estate investing", "index funds", "401k"],
    "growth": ["best stocks to buy", "S&P 500", "mutual funds"],
    "speculation": ["crypto", "bitcoin", "altcoins", "meme stocks"],
    "leverage": ["leveraged ETF", "options trading", "margin trading", "day trading"],
}

# 3. Binge-Watching Escapism Index — binge-watching is associated with
# stress, anxiety, depression, and loneliness; primary motivation is
# escaping from reality (IJERPH 2022 systematic review).
ESCAPISM_BASKETS = {
    "binge": ["binge watching", "best shows to binge", "Netflix marathon", "what to watch"],
}

# 4. Dating App Social Isolation Index — frequent dating app use is
# associated with higher depression/anxiety/loneliness (17-year
# meta-analysis, ~26,000 people); usage surged during COVID isolation
# but has since declined with burnout.
DATING_ISOLATION_BASKETS = {
    "dating": ["Tinder", "Bumble", "Hinge", "dating apps", "online dating"],
    "social": ["events near me", "meetup", "volunteer near me", "classes near me"],
}

# 5. Divorce and Birth Rate Confidence Index — unemployment strongly
# predicted divorce filings during the Great Recession; consumer
# confidence (more than unemployment itself) predicted fertility
# decline over the same period (Demographic Research, 2017).
FAMILY_CONFIDENCE_BASKETS = {
    "divorce": ["divorce lawyer", "filing for divorce", "divorce papers", "marriage counseling"],
    "birth_positive": ["baby names", "pregnancy", "trying to conceive", "fertility"],
}

# 6. Wedding Industry Confidence Index — marriage rates haven't fully
# recovered from COVID; weddings require confidence in future financial
# stability, so couples defer during economic uncertainty.
WEDDING_CONFIDENCE_BASKETS = {
    "wedding_confident": ["wedding venues", "engagement rings", "wedding planning", "wedding photographer"],
}

# 7. Fitness Spending Shift Index — during economic stress, consumers
# shift from premium gym memberships to home/affordable alternatives
# (home fitness equipment sales +5,800% during COVID; Peloton/Bowflex
# struggles post-pandemic as preferences shifted).
FITNESS_SHIFT_BASKETS = {
    "wellness_investment": ["gym membership", "personal trainer", "yoga classes", "pilates studio"],
    "frugal_fitness": ["home workout", "bodyweight exercises", "running", "free workout apps"],
}

ALL_BASKET_GROUPS = {
    "fat_sugar": FAT_SUGAR_BASKETS,
    "fear_greed": FEAR_GREED_BASKETS,
    "escapism": ESCAPISM_BASKETS,
    "dating_isolation": DATING_ISOLATION_BASKETS,
    "family_confidence": FAMILY_CONFIDENCE_BASKETS,
    "wedding_confidence": WEDDING_CONFIDENCE_BASKETS,
    "fitness_shift": FITNESS_SHIFT_BASKETS,
}

for _group_name, _baskets in ALL_BASKET_GROUPS.items():
    for _basket_name, _keywords in _baskets.items():
        assert len(_keywords) <= MAX_KEYWORDS_PER_BASKET, (
            f"{_group_name}.{_basket_name} exceeds pytrends' "
            f"{MAX_KEYWORDS_PER_BASKET}-keyword limit"
        )


def _date_range(years: int = ROLLING_WINDOW_YEARS) -> str:
    end = dt.date.today()
    start = end.replace(year=end.year - years)
    return f"{start.isoformat()} {end.isoformat()}"


def fetch_basket_interest(
    pytrend, keywords: list[str], geo: str = "US", max_retries: int = 1
) -> pd.DataFrame | None:
    """
    Runs one build_payload()+interest_over_time() call for `keywords`
    (a single basket, <=5 terms) over the rolling window, and returns a
    DataFrame indexed by week with one column per keyword (the
    isPartial column dropped). Returns None (logged, not raised) if the
    lookup fails even after retrying — the whole feature computation
    degrades gracefully to "this basket unavailable" rather than
    crashing the run.
    """
    for attempt in range(max_retries + 1):
        try:
            pytrend.build_payload(
                keywords, cat=0, timeframe=_date_range(), geo=geo, gprop=""
            )
            df = pytrend.interest_over_time()
        except Exception as exc:  # noqa: BLE001 - unofficial API, log and continue
            log.warning(
                "Google Trends basket lookup failed for %s (attempt %d/%d): %s",
                keywords,
                attempt + 1,
                max_retries + 1,
                exc,
            )
            if attempt < max_retries:
                time.sleep(10)
            continue

        if df is None or df.empty:
            log.warning("Google Trends returned no data for basket %s", keywords)
            return None

        return df.drop(columns=["isPartial"], errors="ignore")

    return None


def rolling_zscore(
    series: pd.Series,
    window: int = ROLLING_WINDOW_WEEKS,
    min_periods: int = MIN_PERIODS_WEEKS,
) -> pd.Series:
    """
    Converts an interest series to a rolling z-score: how many standard
    deviations above/below ITS OWN recent average this period's value
    is. NaN for the first `min_periods` periods of any series, by
    design (see module docstring). Defaults match this module's own
    weekly live fetch (13-week window); pass different values for
    other cadences — e.g. features/trends_reconcile.py reuses this on
    MONTHLY historical data with a 3-month window, the monthly
    equivalent of "13 weeks ~ 90 days."
    """
    rolling_mean = series.rolling(window=window, min_periods=min_periods).mean()
    rolling_std = series.rolling(window=window, min_periods=min_periods).std()
    return (series - rolling_mean) / rolling_std


def fetch_and_zscore_baskets(baskets: dict, pytrend=None, geo: str = "US") -> pd.DataFrame:
    """
    Fetches every basket in `baskets` (one build_payload() call each,
    politely spaced), z-scores every keyword individually, and pools
    them into one wide weekly DataFrame — one column per keyword across
    ALL baskets in the group. A basket that fails to fetch simply
    contributes no columns, rather than aborting the whole group.
    """
    from pytrends.request import TrendReq

    pytrend = pytrend or TrendReq(hl="en-US", tz=360)
    zscored_by_keyword: dict[str, pd.Series] = {}

    items = list(baskets.items())
    for i, (name, keywords) in enumerate(items):
        log.info("Fetching basket '%s': %s", name, keywords)
        df = fetch_basket_interest(pytrend, keywords, geo=geo)
        if df is not None:
            zscored_by_keyword.update(df.apply(rolling_zscore).to_dict(orient="series"))
        if i < len(items) - 1:
            time.sleep(BASKET_REQUEST_DELAY_SECONDS)

    if not zscored_by_keyword:
        return pd.DataFrame()

    z = pd.DataFrame(zscored_by_keyword)
    z.index.name = "week_ending"
    return z


def basket_mean(z: pd.DataFrame, baskets: dict, *basket_names: str) -> pd.Series:
    """Mean z-score across every keyword in the named basket(s), pooled
    (not a mean-of-basket-means) so unequal basket sizes are weighted
    by keyword, not by basket. Missing keywords are simply excluded."""
    cols = [
        kw
        for basket_name in basket_names
        for kw in baskets[basket_name]
        if kw in z.columns
    ]
    return z[cols].mean(axis=1) if cols else pd.Series(index=z.index, dtype=float)


def compute_fat_sugar_indices(z: pd.DataFrame) -> pd.DataFrame:
    if z.empty:
        return pd.DataFrame()
    result = pd.DataFrame(index=z.index)
    result.index.name = "week_ending"
    result["fat_craving_index"] = basket_mean(z, FAT_SUGAR_BASKETS, "fat")
    result["sugar_craving_index"] = basket_mean(z, FAT_SUGAR_BASKETS, "sugar")
    result["fat_sugar_ratio"] = result["fat_craving_index"] - result["sugar_craving_index"]
    return result


def fetch_fat_sugar_indices(geo: str = "US") -> pd.DataFrame:
    return compute_fat_sugar_indices(fetch_and_zscore_baskets(FAT_SUGAR_BASKETS, geo=geo))


def compute_fear_greed_indices(z: pd.DataFrame) -> pd.DataFrame:
    """
    Composites are computed from POOLED per-keyword z-scores (not a
    mean-of-basket-means), so composites spanning baskets of different
    sizes (e.g. speculation + leverage) weight every keyword equally
    regardless of which basket it came from.
    """
    if z.empty:
        return pd.DataFrame()
    result = pd.DataFrame(index=z.index)
    result.index.name = "week_ending"
    result["safety_index"] = basket_mean(z, FEAR_GREED_BASKETS, "safety")
    result["speculation_index"] = basket_mean(z, FEAR_GREED_BASKETS, "speculation", "leverage")
    result["fear_greed_ratio"] = result["safety_index"] - result["speculation_index"]
    result["asset_spectrum_zscore"] = basket_mean(
        z, FEAR_GREED_BASKETS, "growth", "speculation", "leverage"
    ) - basket_mean(z, FEAR_GREED_BASKETS, "safety", "stability")
    return result


def fetch_fear_greed_indices(geo: str = "US") -> pd.DataFrame:
    return compute_fear_greed_indices(fetch_and_zscore_baskets(FEAR_GREED_BASKETS, geo=geo))


def compute_escapism_indices(z: pd.DataFrame) -> pd.DataFrame:
    if z.empty:
        return pd.DataFrame()
    result = pd.DataFrame(index=z.index)
    result.index.name = "week_ending"
    result["escapism_index"] = basket_mean(z, ESCAPISM_BASKETS, "binge")
    return result


def fetch_escapism_indices(geo: str = "US") -> pd.DataFrame:
    return compute_escapism_indices(fetch_and_zscore_baskets(ESCAPISM_BASKETS, geo=geo))


def compute_dating_isolation_indices(z: pd.DataFrame) -> pd.DataFrame:
    if z.empty:
        return pd.DataFrame()
    result = pd.DataFrame(index=z.index)
    result.index.name = "week_ending"
    result["dating_app_index"] = basket_mean(z, DATING_ISOLATION_BASKETS, "dating")
    result["social_engagement_index"] = basket_mean(z, DATING_ISOLATION_BASKETS, "social")
    result["social_withdrawal_ratio"] = (
        result["dating_app_index"] - result["social_engagement_index"]
    )
    return result


def fetch_dating_isolation_indices(geo: str = "US") -> pd.DataFrame:
    return compute_dating_isolation_indices(
        fetch_and_zscore_baskets(DATING_ISOLATION_BASKETS, geo=geo)
    )


def compute_family_confidence_indices(z: pd.DataFrame) -> pd.DataFrame:
    if z.empty:
        return pd.DataFrame()
    result = pd.DataFrame(index=z.index)
    result.index.name = "week_ending"
    result["relationship_stress_index"] = basket_mean(z, FAMILY_CONFIDENCE_BASKETS, "divorce")
    result["family_planning_confidence"] = basket_mean(
        z, FAMILY_CONFIDENCE_BASKETS, "birth_positive"
    )
    result["family_confidence_ratio"] = (
        result["family_planning_confidence"] - result["relationship_stress_index"]
    )
    return result


def fetch_family_confidence_indices(geo: str = "US") -> pd.DataFrame:
    return compute_family_confidence_indices(
        fetch_and_zscore_baskets(FAMILY_CONFIDENCE_BASKETS, geo=geo)
    )


def compute_wedding_confidence_indices(z: pd.DataFrame) -> pd.DataFrame:
    if z.empty:
        return pd.DataFrame()
    result = pd.DataFrame(index=z.index)
    result.index.name = "week_ending"
    result["wedding_confidence_index"] = basket_mean(
        z, WEDDING_CONFIDENCE_BASKETS, "wedding_confident"
    )
    return result


def fetch_wedding_confidence_indices(geo: str = "US") -> pd.DataFrame:
    return compute_wedding_confidence_indices(
        fetch_and_zscore_baskets(WEDDING_CONFIDENCE_BASKETS, geo=geo)
    )


def compute_fitness_shift_indices(z: pd.DataFrame) -> pd.DataFrame:
    if z.empty:
        return pd.DataFrame()
    result = pd.DataFrame(index=z.index)
    result.index.name = "week_ending"
    result["wellness_investment_index"] = basket_mean(
        z, FITNESS_SHIFT_BASKETS, "wellness_investment"
    )
    result["frugal_fitness_index"] = basket_mean(z, FITNESS_SHIFT_BASKETS, "frugal_fitness")
    result["fitness_retrenchment_ratio"] = (
        result["frugal_fitness_index"] - result["wellness_investment_index"]
    )
    return result


def fetch_fitness_shift_indices(geo: str = "US") -> pd.DataFrame:
    return compute_fitness_shift_indices(fetch_and_zscore_baskets(FITNESS_SHIFT_BASKETS, geo=geo))


COMPUTE_GROUP_FUNCTIONS = {
    "fat_sugar": compute_fat_sugar_indices,
    "fear_greed": compute_fear_greed_indices,
    "escapism": compute_escapism_indices,
    "dating_isolation": compute_dating_isolation_indices,
    "family_confidence": compute_family_confidence_indices,
    "wedding_confidence": compute_wedding_confidence_indices,
    "fitness_shift": compute_fitness_shift_indices,
}


FEATURE_GROUP_FETCHERS = {
    "fat_sugar": fetch_fat_sugar_indices,
    "fear_greed": fetch_fear_greed_indices,
    "escapism": fetch_escapism_indices,
    "dating_isolation": fetch_dating_isolation_indices,
    "family_confidence": fetch_family_confidence_indices,
    "wedding_confidence": fetch_wedding_confidence_indices,
    "fitness_shift": fetch_fitness_shift_indices,
}


def compute_composites(combined: pd.DataFrame) -> pd.DataFrame:
    """
    Computes the 4 cross-feature composites from the source document on
    top of an already-assembled wide DataFrame of group indices (one
    column per index, e.g. from concatenating COMPUTE_GROUP_FUNCTIONS'
    outputs). A missing input column just means `safe_mean` averages
    over whatever IS present rather than raising a KeyError — shared by
    both the live path (fetch_all_sentiment_proxies) and the historical
    reconciliation path (features/trends_reconcile.py), so the composite
    formulas only live in one place.
    """

    def safe_mean(cols: list[str]) -> pd.Series:
        present = [c for c in cols if c in combined.columns]
        if not present:
            return pd.Series(index=combined.index, dtype=float)
        return combined[present].mean(axis=1)

    combined["desperation_composite"] = safe_mean(
        ["relationship_stress_index", "fitness_retrenchment_ratio"]
    )
    combined["future_commitment_composite"] = safe_mean(
        ["family_planning_confidence", "wedding_confidence_index", "wellness_investment_index"]
    )
    combined["escapism_composite"] = safe_mean(
        ["escapism_index", "fat_sugar_ratio", "social_withdrawal_ratio"]
    )
    # NOTE: no separate "fear_greed_composite" column — it was previously
    # just a copy of asset_spectrum_zscore (the fear-greed group's own
    # composite), a redundant duplicate column with no distinct signal.
    # asset_spectrum_zscore (from fetch_fear_greed_indices()) IS the
    # fear-greed composite; use it directly.
    combined["overall_confidence_index"] = (
        combined["future_commitment_composite"] - combined["desperation_composite"]
    )

    return combined


def fetch_all_sentiment_proxies(geo: str = "US") -> pd.DataFrame:
    """
    Fetches every feature group and combines them into one wide weekly
    DataFrame via an outer join on week_ending, then computes the
    cross-feature composites from the source document. A feature group
    that returns no data at all simply contributes no columns — see
    compute_composites()'s use of `safe_mean`.
    """
    frames = []
    for name, fetch_fn in FEATURE_GROUP_FETCHERS.items():
        log.info("Fetching feature group '%s'", name)
        df = fetch_fn(geo=geo)
        if df.empty:
            log.warning("Feature group '%s' returned no data.", name)
        frames.append(df)

    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        log.warning("All feature groups returned no data — nothing to save.")
        return pd.DataFrame()

    combined = pd.concat(non_empty, axis=1, join="outer").sort_index()
    return compute_composites(combined)


def save_to_csv(df: pd.DataFrame, output_dir: str | Path = DATA_DIR) -> Path:
    """
    Writes the weekly series, MERGING with whatever is already on disk
    rather than blindly overwriting it.

    WHY THIS MERGES (this file used to be overwritten outright, and it
    cost real data): every run re-fetches all 15 Google Trends baskets,
    and any basket that fails is simply ABSENT from that run's frame.
    Because the file was rewritten in full, a partly-failed run silently
    replaced good history with a narrower file, and a fully-failed run
    replaced it with an EMPTY one. Observed directly in git history over
    11 consecutive daily runs (2026-08-02..08-12), where the column
    count swung 20, 1, 15, 8, 6, 21, 23, 15, 23, 1 — three of those runs
    wiped the file to 0 rows and a single 'index' column, taking all 262
    weeks of history with them, and downstream
    features/build_feature_matrix.py then died on the missing
    'week_ending' column.

    Merge semantics, chosen to keep the ORIGINAL benefit of rewriting in
    full (a later successful run repairs earlier gaps — see the
    README's note on speculation_index/fear_greed_ratio self-healing)
    while removing the ability to destroy history:
      - union of columns and of weeks, so a basket missing from THIS
        run keeps its previously-fetched values;
      - a fresh non-null value always wins over a stored one, so
        corrections and backfills still propagate;
      - a stored value is only ever replaced by a real number, never by
        NaN.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "sentiment_proxies_weekly.csv"

    fresh = df.copy()
    fresh.index = pd.to_datetime(fresh.index)

    if out_path.exists():
        try:
            stored = pd.read_csv(out_path)
            if "week_ending" in stored.columns:
                stored["week_ending"] = pd.to_datetime(stored["week_ending"])
                stored = stored.set_index("week_ending")
                # combine_first: fresh wins where it has a real value,
                # stored fills every remaining hole.
                merged = fresh.combine_first(stored)
                gained = set(stored.columns) - set(fresh.columns)
                if gained:
                    log.warning(
                        "%d column(s) missing from this run were preserved from "
                        "the existing file (basket fetch likely failed): %s",
                        len(gained), sorted(gained),
                    )
                fresh = merged
            else:
                log.warning(
                    "Existing %s has no 'week_ending' column (a previous run "
                    "wrote an empty frame) — it is being replaced, not merged.",
                    out_path,
                )
        except Exception as exc:
            # REFUSE, don't fall back to overwriting. An earlier version
            # of this handler wrote the current run's data alone when the
            # merge raised, which is the exact data loss this whole
            # function exists to prevent — and it duly destroyed 259
            # weeks of live history the first time a caller passed a
            # frame with duplicate columns. A failed merge means we do
            # not know how to combine the two safely, which is never a
            # reason to discard one of them.
            log.error(
                "Refusing to write %s: merging with the existing file failed "
                "(%s: %s). The file is UNCHANGED. Fix the cause and re-run — "
                "this run's data was not saved.",
                out_path, type(exc).__name__, exc,
            )
            return out_path

    if fresh.empty or fresh.dropna(how="all").empty:
        log.error(
            "Refusing to write %s: this run produced no usable data and "
            "writing it would destroy any existing history. Leaving the "
            "file untouched.", out_path,
        )
        return out_path

    fresh = fresh.sort_index()
    out_df = fresh.reset_index().rename(columns={"index": "week_ending"})
    if "week_ending" in out_df.columns:
        out_df["week_ending"] = pd.to_datetime(out_df["week_ending"]).dt.date.astype(
            str
        )
    out_df.to_csv(out_path, index=False)

    return out_path


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    df = fetch_all_sentiment_proxies()
    out_path = save_to_csv(df)
    log.info("Saved %d weekly rows to %s", len(df), out_path)


if __name__ == "__main__":
    main()
