"""
Trends Stitch Backfill: Weekly Mood Proxies Beyond Google's 5-Year Wall
------------------------------------------------------------------------------

Extends data/sentiment_proxies_weekly.csv backwards while KEEPING NATIVE
WEEKLY GRANULARITY, by fetching two overlapping <=5-year windows per
basket and rescaling the older one onto the newer one's scale using
their overlap.

WHY THIS IS NEEDED: Google Trends silently changes granularity based on
the requested range — weekly for ranges up to ~5 years, MONTHLY beyond
that, and (confirmed live) roughly YEARLY for a ~22-year request.
dataCollection/daily/sentiment_proxies_source.py therefore uses a rolling 5-year
window, which caps the live series at ~262 weeks. Asking for 10 years
directly does not give 520 weekly points; it gives ~120 monthly ones,
which the 13-week rolling z-score logic would silently misinterpret.
This module gets the extra years at full weekly resolution instead.

>>> READ THIS FIRST — WHY RESCALING IS REQUIRED, NOT OPTIONAL <<<
  Google Trends normalizes every response to 0-100 RELATIVE TO THE
  MAXIMUM WITHIN THAT REQUEST. Two windows over the same keyword are
  therefore on different, incomparable scales: a value of 80 in the
  2016-2021 window and 80 in the 2021-2026 window do not mean the same
  level of search interest. Concatenating them raw would manufacture a
  step change at the join date that looks exactly like a real shift in
  public mood — the same class of error this project refuses elsewhere
  when it keeps differently-sampled news signals in separate columns.

  The fix is to request the two windows with a deliberate OVERLAP, and
  use the overlap to solve for the single scale factor between them.
  Both windows measure the same weeks there, so their ratio in that
  region is the conversion between the scales.

  SCALE FACTOR = median(new/old) OVER THE OVERLAP, not the mean: the
  ratio is a quotient of small integers (Trends returns whole numbers
  0-100), so a handful of near-zero denominators produce enormous
  outlier ratios that would wreck a mean. The median ignores them.
  Weeks where either side is below MIN_RATIO_VALUE are dropped from the
  estimate entirely for the same reason.

READ THIS FIRST (the rest):
  - IT STITCHES RAW INTEREST, THEN Z-SCORES — never the other way
    round. Z-scoring first would bake each window's own rolling
    mean/std into the values before they were on a common scale, so
    the join would still be wrong and the 13-week window straddling
    the join would be computed across two different scales. Order
    matters: fetch raw -> rescale -> concatenate -> z-score -> indices.
  - IT REUSES sentiment_proxies_source.py'S FORMULAS DIRECTLY —
    rolling_zscore(), COMPUTE_GROUP_FUNCTIONS and compute_composites()
    are imported, not reimplemented. The indices this produces are
    therefore the same instrument as the live file's, which is what
    makes the two safe to combine into one column (unlike, say, the
    GDELT DOC API vs BigQuery tone series, which are NOT the same
    instrument and are deliberately kept apart). If a basket or
    formula changes there, this module follows automatically.
  - OUTPUT MERGES INTO data/sentiment_proxies_weekly.csv, using that
    module's own merge-don't-overwrite writer: existing weeks win
    where they already have a real value, and this backfill only fills
    holes. The live file is the authority for the period it covers,
    because those weeks were computed inside a single un-rescaled
    window and are therefore the most trustworthy version of
    themselves.
  - RESUMABLE / CHEAP TO RETRY. pytrends is rate-limited and flaky; a
    basket that fails contributes nothing rather than aborting the run
    (matching sentiment_proxies_source.py's behaviour), and because
    the writer merges, re-running only improves the file. There are
    only ~15 baskets x 2 windows = ~30 requests, so a full run is
    minutes, not hours — unlike the GDELT backfills.
  - VERIFY THE JOIN BEFORE TRUSTING IT. --report prints, per keyword,
    how many overlap weeks the scale factor was estimated from and
    what it came out as. A factor near 1.0 means the two windows
    already agreed; a wild factor (or an estimate from very few weeks)
    means that keyword's stitch is unreliable, and the affected index
    should be treated with suspicion.

Usage:
    python -m dataCollection.backfills.trends_stitch_backfill --report       # fetch, stitch, show diagnostics, DON'T write
    python -m dataCollection.backfills.trends_stitch_backfill                # ...and merge into the weekly file
    python -m dataCollection.backfills.trends_stitch_backfill --years-back 15   # three windows instead of two

Output: merged into data/sentiment_proxies_weekly.csv
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import time
from pathlib import Path

import pandas as pd

from ..paths import DATA_DIR
from ..daily.sentiment_proxies_source import (
    ALL_BASKET_GROUPS,
    BASKET_REQUEST_DELAY_SECONDS,
    COMPUTE_GROUP_FUNCTIONS,
    compute_composites,
    rolling_zscore,
    save_to_csv,
)

log = logging.getLogger(__name__)

# Same file sentiment_proxies_source.save_to_csv() writes.
OUTPUT_PATH = DATA_DIR / "sentiment_proxies_weekly.csv"

WINDOW_YEARS = 5          # Google's weekly-granularity ceiling
OVERLAP_MONTHS = 12       # shared span used to solve for the scale factor
MIN_OVERLAP_WEEKS = 8     # below this, a scale factor is not trustworthy
MIN_RATIO_VALUE = 5.0     # ignore near-zero weeks when estimating the ratio
DEFAULT_YEARS_BACK = 10


def build_windows(years_back: int) -> list[tuple[dt.date, dt.date]]:
    """
    Overlapping <=5-year windows covering `years_back` years, newest
    first. Each is short enough for weekly granularity, and each
    overlaps its neighbour by OVERLAP_MONTHS so a scale factor can be
    estimated.
    """
    today = dt.date.today()
    windows, end = [], today
    earliest = today.replace(year=today.year - years_back)
    while True:
        start = end.replace(year=end.year - WINDOW_YEARS)
        windows.append((start, end))
        if start <= earliest:
            break
        # Step back, retaining OVERLAP_MONTHS of shared coverage.
        end = start + pd.DateOffset(months=OVERLAP_MONTHS)
        end = dt.date(end.year, end.month, end.day)
    return windows


def fetch_window(pytrend, keywords: list[str], start: dt.date, end: dt.date,
                 geo: str = "US", max_retries: int = 2) -> pd.DataFrame | None:
    """One basket over one explicit window. Returns None on failure
    (logged, never raised) — a missing basket degrades the run, it does
    not abort it."""
    timeframe = f"{start.isoformat()} {end.isoformat()}"
    for attempt in range(max_retries + 1):
        try:
            pytrend.build_payload(keywords, cat=0, timeframe=timeframe, geo=geo, gprop="")
            frame = pytrend.interest_over_time()
        except Exception as exc:  # noqa: BLE001 - unofficial API
            log.warning("Basket %s window %s failed (attempt %d/%d): %s",
                        keywords, timeframe, attempt + 1, max_retries + 1, exc)
            if attempt < max_retries:
                time.sleep(10)
            continue
        if frame is None or frame.empty:
            log.warning("No data for basket %s over %s", keywords, timeframe)
            return None
        return frame.drop(columns=["isPartial"], errors="ignore")
    return None


def scale_factor(new: pd.Series, old: pd.Series) -> tuple[float | None, int]:
    """
    Multiplier putting `old` onto `new`'s scale, from their overlap.
    Returns (factor, n_weeks_used); (None, n) when there is not enough
    usable overlap. Median of the ratio, ignoring near-zero weeks — see
    the module docstring on why not the mean.
    """
    joined = pd.concat([new.rename("new"), old.rename("old")], axis=1, sort=True).dropna()
    usable = joined[(joined["new"] >= MIN_RATIO_VALUE) & (joined["old"] >= MIN_RATIO_VALUE)]
    if len(usable) < MIN_OVERLAP_WEEKS:
        return None, len(usable)
    return float((usable["new"] / usable["old"]).median()), len(usable)


def stitch_keyword(windows_newest_first: list[pd.Series], name: str,
                   diagnostics: list[dict]) -> pd.Series:
    """
    Splices one keyword's windows into a single series, newest window
    taken as the reference scale. Each older window is rescaled onto the
    running result, then contributes ONLY the weeks the result does not
    already have — the newer window is always preferred where both
    exist, since it needed no rescaling and has accumulated less error.
    """
    result = windows_newest_first[0].dropna()
    for older in windows_newest_first[1:]:
        older = older.dropna()
        if older.empty:
            continue
        factor, n = scale_factor(result, older)
        diagnostics.append({
            "keyword": name,
            "overlap_weeks": n,
            "scale_factor": round(factor, 4) if factor is not None else None,
            "extended_from": str(older.index.min().date()),
        })
        if factor is None:
            log.warning(
                "Keyword %r: only %d usable overlap weeks (need %d) — NOT "
                "extending past %s rather than guessing a scale factor",
                name, n, MIN_OVERLAP_WEEKS, result.index.min().date(),
            )
            continue
        rescaled = older * factor
        result = pd.concat([rescaled[~rescaled.index.isin(result.index)], result],
                           sort=True).sort_index()
    return result


def backfill(years_back: int = DEFAULT_YEARS_BACK, geo: str = "US"
             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (indices_frame, diagnostics_frame)."""
    from pytrends.request import TrendReq

    pytrend = TrendReq(hl="en-US", tz=360)
    windows = build_windows(years_back)
    log.info("Windows (newest first): %s",
             ", ".join(f"{s}..{e}" for s, e in windows))

    diagnostics: list[dict] = []
    group_frames: dict[str, pd.DataFrame] = {}

    for group_name, baskets in ALL_BASKET_GROUPS.items():
        stitched: dict[str, pd.Series] = {}
        for basket_name, keywords in baskets.items():
            per_window = []
            for start, end in windows:
                frame = fetch_window(pytrend, keywords, start, end, geo=geo)
                per_window.append(frame)
                time.sleep(BASKET_REQUEST_DELAY_SECONDS)
            if all(f is None for f in per_window):
                log.warning("Basket '%s' unavailable in every window — skipped", basket_name)
                continue
            for kw in keywords:
                series_by_window = [f[kw] for f in per_window if f is not None and kw in f]
                if series_by_window:
                    stitched[kw] = stitch_keyword(series_by_window, kw, diagnostics)

        if not stitched:
            log.warning("Group '%s' produced nothing", group_name)
            continue

        z = pd.DataFrame(stitched).sort_index().apply(rolling_zscore)
        z.index.name = "week_ending"
        group_frames[group_name] = COMPUTE_GROUP_FUNCTIONS[group_name](z)
        log.info("Group '%s': %d weeks, %s -> %s",
                 group_name, len(z), z.index.min().date(), z.index.max().date())

    if not group_frames:
        return pd.DataFrame(), pd.DataFrame(diagnostics)

    combined = pd.concat(group_frames.values(), axis=1).sort_index()
    # compute_composites() ADDS its columns to the frame it is given and
    # returns that same frame — it does not return the composites alone.
    # Concatenating its result would duplicate every column (and a frame
    # with duplicate labels cannot be combine_first'd, which is exactly
    # how this failed the first time).
    combined = compute_composites(combined)
    combined.index.name = "week_ending"
    if combined.columns.duplicated().any():
        dupes = sorted(set(combined.columns[combined.columns.duplicated()]))
        raise RuntimeError(
            f"Refusing to return a frame with duplicate columns: {dupes}. "
            "Downstream merging cannot handle duplicate labels."
        )
    return combined, pd.DataFrame(diagnostics)


def restrict_to_gaps(fresh: pd.DataFrame) -> pd.DataFrame:
    """
    Blanks any cell the live file already has a real value for, so this
    backfill can only ever FILL HOLES.

    This is load-bearing. sentiment_proxies_source.save_to_csv() merges
    with `fresh.combine_first(stored)` — fresh wins — which is right for
    that module (a new live fetch should correct an older one) and wrong
    here. The weeks the live file covers were computed inside a single
    un-rescaled Google Trends window; the values this module produces for
    those same weeks passed through a scale-factor estimate and are
    strictly less trustworthy. Letting them win would degrade good data
    to extend bad data. Restricting first means the subsequent
    combine_first is a no-op wherever the live file already spoke.
    """
    if not OUTPUT_PATH.exists():
        return fresh
    stored = pd.read_csv(OUTPUT_PATH)
    if "week_ending" not in stored.columns:
        log.warning("%s has no week_ending column — contributing everything.", OUTPUT_PATH)
        return fresh
    stored["week_ending"] = pd.to_datetime(stored["week_ending"])
    stored = stored.set_index("week_ending")

    restricted = fresh.copy()
    overlapping_cols = [c for c in restricted.columns if c in stored.columns]
    kept_before = int(restricted.notna().sum().sum())
    for col in overlapping_cols:
        already = stored[col].reindex(restricted.index).notna()
        restricted.loc[already, col] = pd.NA
    restricted = restricted.dropna(how="all")
    log.info(
        "Restricted to gaps: %d of %d values contributed (%d already covered by "
        "the live file and left untouched)",
        int(restricted.notna().sum().sum()), kept_before,
        kept_before - int(restricted.notna().sum().sum()),
    )
    return restricted


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(
        description="Extend the weekly mood proxies past Google Trends' 5-year "
                    "weekly-granularity wall by stitching overlapping windows.")
    parser.add_argument("--years-back", type=int, default=DEFAULT_YEARS_BACK)
    parser.add_argument("--geo", default="US")
    parser.add_argument("--report", action="store_true",
                        help="Print stitch diagnostics and DO NOT write.")
    args = parser.parse_args()

    frame, diagnostics = backfill(args.years_back, args.geo)

    if not diagnostics.empty:
        print("\n=== stitch diagnostics (scale factor per keyword) ===")
        print(diagnostics.to_string(index=False))
        bad = diagnostics[diagnostics.scale_factor.isna()]
        wild = diagnostics[diagnostics.scale_factor.notna() &
                           ((diagnostics.scale_factor > 5) | (diagnostics.scale_factor < 0.2))]
        if not bad.empty:
            print(f"\n{len(bad)} keyword(s) NOT extended — insufficient overlap.")
        if not wild.empty:
            print(f"\n{len(wild)} keyword(s) with an extreme scale factor — inspect before trusting:")
            print(wild.to_string(index=False))

    if frame.empty:
        log.error("Nothing produced — not writing.")
        raise SystemExit(1)

    print(f"\nStitched result: {len(frame)} weeks, "
          f"{frame.index.min().date()} -> {frame.index.max().date()}")

    if args.report:
        log.info("--report: not writing. Re-run without it to merge.")
        return

    contribution = restrict_to_gaps(frame)
    if contribution.empty:
        log.info("Nothing new to add — the live file already covers everything.")
        return
    print(f"Contributing {len(contribution)} weeks the live file lacks "
          f"({contribution.index.min().date()} -> {contribution.index.max().date()})")
    out_path = save_to_csv(contribution)
    log.info("Merged into %s", out_path)


if __name__ == "__main__":
    main()
