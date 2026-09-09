"""
News Backfill: Historical GDELT Daily News Tone & Volume (DOC API)
------------------------------------------------------------------

>>> LEGACY — PREFER dataCollection/gdelt_bq_backfill.py <<<
  The DOC API this module uses is rate-limited to the point of being
  unusable for backfilling. Measured 2026-08-12: one year-chunk burned
  ~10 minutes across 4 retries and returned nothing. The 429 body says
  "Please limit requests to one every 5 seconds" while this module
  already spaces requests at 30s, so it cannot be fixed by being
  politer, and a browser User-Agent (which fixed Cboe's CDN) changes
  nothing. The resulting file has real multi-year holes — avg_tone is
  entirely absent for 2023 and 2024, exactly the years inside the
  feature window.

  dataCollection/gdelt_bq_backfill.py queries the same corpus through the
  gdelt-bq BigQuery public dataset instead: one SQL query, no rate
  limit, uniform daily coverage 2015-02 to present (99.6% of days),
  for ~18% of a free monthly quota. It writes alongside this module's
  output under separate metric names. This module is kept only because
  its data already exists and the two series are a useful cross-check
  (they correlate +0.77 where they overlap).

One-time (or occasional) HISTORICAL backfill for a general "how
negative/positive was the news, and how much of it was there" daily
signal — the news-side counterpart to trends_backfill.py. Unlike
news_source.py (today's actual headlines via APITube), this pulls
GDELT's own aggregate daily tone/volume time series, which is the only
practical way to get YEARS of coverage without paginating through
individual headlines one API call at a time.

READ THIS FIRST:
  - GDELT's DOC 2.0 API (https://api.gdeltproject.org/api/v2/doc/doc)
    officially only guarantees date-range queries for the last ~3
    months. Requesting older explicit startdatetime/enddatetime pairs
    IS confirmed live (July 2026) to return real data going back to at
    least 2020 — but this is undocumented, best-effort behavior per
    GDELT's own docs, not a supported historical-archive endpoint. If
    GDELT tightens this, older chunks will simply come back empty
    (logged, not fatal) rather than erroring the whole run. A fully
    GUARANTEED path to deep history exists — the gdelt-bq BigQuery
    public dataset, or downloading+aggregating GDELT's raw 15-minute
    CSV export files from data.gdeltproject.org — but both require
    infrastructure (a GCP project, or bulk file processing) beyond a
    REST call, so they're out of scope for this script.
  - QUERY: uses `sourcecountry:US` with no keyword/artist filter — the
    broadest "what's the tone of US news coverage" signal GDELT
    supports, matching this project's "general, not scoped to an
    artist" design (see build_dataset.py's docstring).
  - TWO SERIES per chunk: `mode=timelinetone` (GDELT's own average
    article tone, roughly -100 very negative to +100 very positive —
    NOT the same scale as this project's VADER compound score) and
    `mode=timelinevol` (coverage volume as a % of everything GDELT
    monitored that day — a rough "how much was in the news" proxy,
    independent of tone).
  - GRANULARITY: daily, for the entire backfill — GDELT's DOC API
    doesn't have the weekly/monthly degradation Google Trends has for
    older date ranges.
  - RATE LIMITING IS SEVERE IN PRACTICE, WORSE THAN DOCUMENTED: GDELT's
    own docs say "one request per 5 seconds," but live testing (July
    2026) showed 429s persisting for 10+ minutes straight regardless of
    spacing (10s, 20s, even a single request 5 minutes after the last
    failure still 429'd) — this looks like a longer-lived, possibly
    IP-level penalty triggered by a burst of requests, not a simple
    per-request throttle. GDELT sends no Retry-After header, so the
    exact reset window is unknown. This script uses a conservative
    fixed delay plus a bounded exponential backoff per chunk (worst
    case ~3 attempts x up to 270s), then moves on and tries the NEXT
    chunk rather than retrying forever — if the lockout clears partway
    through a run, later chunks still succeed even if earlier ones
    didn't. Treat a full run as taking anywhere from ~15 minutes (if
    unthrottled) to a few hours (worst case, mostly spent in backoff);
    this is meant to run occasionally and unattended, not as part of
    the daily pipeline. If a run comes back mostly/entirely empty,
    that's the lockout still active, not a bug — wait longer and
    re-run.
  - CHUNKING: one request per (year, series) — chunking by calendar
    year keeps each request's payload reasonable and means a single
    failed chunk only costs one year of one series, not the whole run.

Output: data/news_historical_daily.csv — long format, one row per
(date, metric), rewritten in full each run (same pattern as
trends_historical_raw.csv). Columns: date, metric (avg_tone or
volume_pct), value.

Setup:
    pip install requests pandas   (already dependencies)
    No API key needed — GDELT's DOC API is public/unauthenticated.

    Run standalone: python -m dataCollection.news_backfill   (from the repo
    root — this module uses package-relative imports)
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from pathlib import Path

import pandas as pd
import requests
from .paths import DATA_DIR

log = logging.getLogger(__name__)

GDELT_DOC_API_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_DATA_START = dt.date(2015, 2, 19)  # GDELT 2.0 launch date
GDELT_QUERY = "sourcecountry:US"

GDELT_REQUEST_DELAY_SECONDS = 30.0
MAX_RETRIES = 3
BACKOFF_SECONDS = 90.0  # multiplied by (attempt + 1) on each retry

MODES = {
    "timelinetone": "avg_tone",
    "timelinevol": "volume_pct",
}


def generate_year_chunks(
    start: dt.date = GDELT_DATA_START, end: dt.date | None = None
) -> list[tuple[dt.date, dt.date]]:
    """Returns [(chunk_start, chunk_end), ...] covering `start` to `end`
    (today by default) one calendar year at a time. The first and last
    chunks are clipped to `start`/`end` rather than full calendar years."""
    end = end or dt.date.today()
    chunks = []
    chunk_start = start
    while chunk_start < end:
        chunk_end = min(dt.date(chunk_start.year, 12, 31), end)
        chunks.append((chunk_start, chunk_end))
        chunk_start = dt.date(chunk_start.year + 1, 1, 1)
    return chunks


def fetch_timeline(
    mode: str,
    window_start: dt.date,
    window_end: dt.date,
    query: str = GDELT_QUERY,
) -> pd.Series | None:
    """
    Fetches one GDELT DOC API timeline (`timelinetone` or `timelinevol`)
    for [window_start, window_end] and returns a date-indexed Series of
    values. Returns None (logged, not raised) if the chunk fails even
    after retrying — a missing year/series just means fewer historical
    rows, not a fatal error (see module docstring on undocumented
    historical-range support).
    """
    params = {
        "query": query,
        "mode": mode,
        "startdatetime": window_start.strftime("%Y%m%d000000"),
        "enddatetime": window_end.strftime("%Y%m%d235959"),
        "format": "json",
    }

    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = requests.get(GDELT_DOC_API_URL, params=params, timeout=30)

            if resp.status_code == 429:
                wait = BACKOFF_SECONDS * (attempt + 1)
                log.warning(
                    "GDELT rate-limited on %s %s..%s (attempt %d/%d), "
                    "waiting %.0fs",
                    mode,
                    window_start,
                    window_end,
                    attempt + 1,
                    MAX_RETRIES + 1,
                    wait,
                )
                if attempt < MAX_RETRIES:
                    time.sleep(wait)
                continue

            resp.raise_for_status()
            payload = resp.json()
        except (requests.RequestException, ValueError) as exc:
            log.warning(
                "GDELT fetch failed for %s %s..%s (attempt %d/%d): %s",
                mode,
                window_start,
                window_end,
                attempt + 1,
                MAX_RETRIES + 1,
                exc,
            )
            if attempt < MAX_RETRIES:
                time.sleep(BACKOFF_SECONDS)
            continue

        timeline = payload.get("timeline") or []
        if not timeline:
            log.warning(
                "GDELT returned no timeline data for %s %s..%s",
                mode,
                window_start,
                window_end,
            )
            return None

        points = timeline[0].get("data") or []
        if not points:
            return None

        dates = [pd.to_datetime(p["date"]).date() for p in points]
        values = [p["value"] for p in points]
        return pd.Series(values, index=pd.Index(dates, name="date"))

    return None


def backfill_all() -> pd.DataFrame:
    """
    Fetches both tone and volume timelines for every year chunk since
    GDELT 2.0 launched, and returns one long (date, metric, value)
    DataFrame. A chunk that fails to fetch simply contributes no rows,
    rather than aborting the whole backfill.
    """
    chunks = generate_year_chunks()
    total_requests = len(chunks) * len(MODES)
    log.info(
        "Backfilling %d year-chunks x %d series = %d requests (this will "
        "take a while — see module docstring on GDELT's rate limits)",
        len(chunks),
        len(MODES),
        total_requests,
    )

    done = 0
    frames = []
    for mode, metric_name in MODES.items():
        for window_start, window_end in chunks:
            done += 1
            log.info(
                "[%d/%d] Fetching %s for %s..%s",
                done,
                total_requests,
                mode,
                window_start,
                window_end,
            )
            series = fetch_timeline(mode, window_start, window_end)
            if series is not None:
                df = series.to_frame(name="value").reset_index()
                df["metric"] = metric_name
                frames.append(df)

            if done < total_requests:
                time.sleep(GDELT_REQUEST_DELAY_SECONDS)

    if not frames:
        log.warning("No historical news data collected at all.")
        return pd.DataFrame(columns=["date", "metric", "value"])

    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = combined["date"].astype(str)
    return combined[["date", "metric", "value"]].sort_values(["metric", "date"])


def save_to_csv(df: pd.DataFrame, output_dir: str | Path = DATA_DIR) -> Path:
    """
    Writes the long (date, metric, value) table, MERGING with whatever
    is already on disk rather than overwriting it.

    WHY THIS MERGES: GDELT rate-limits hard enough that a run routinely
    comes back with only some of its year-chunks (the module docstring
    documents 429s persisting 10+ minutes). Because this file used to be
    rewritten in full, a partly-successful re-run would REPLACE years of
    previously-fetched history with whatever the current run happened to
    get — so re-running to fill one gap could destroy six good years.
    That exact failure mode already cost this project data in
    dataCollection/sentiment_proxies_source.py; the same guard is applied here.

    Merge semantics: keyed on (date, metric), a freshly-fetched value
    wins over a stored one — so re-running still repairs or updates
    anything already present — and any (date, metric) the current run
    did not return keeps its stored value. A run that collected nothing
    is refused outright.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "news_historical_daily.csv"

    if df.empty:
        log.error(
            "Refusing to write %s: this run collected no rows and writing "
            "it would destroy existing history. File left untouched.",
            out_path,
        )
        return out_path

    combined = df
    if out_path.exists():
        try:
            stored = pd.read_csv(out_path)
            stored["date"] = stored["date"].astype(str)
            before = len(stored)
            # Fresh rows last so drop_duplicates(keep="last") prefers them.
            combined = pd.concat([stored, df], ignore_index=True)
            combined = combined.drop_duplicates(
                subset=["date", "metric"], keep="last"
            )
            log.info(
                "Merged with existing file: %d stored rows + %d fetched -> %d "
                "(%d preserved from disk)",
                before, len(df), len(combined), len(combined) - len(df),
            )
        except Exception as exc:
            log.warning(
                "Could not merge with existing %s (%s: %s) — writing this "
                "run's rows only.", out_path, type(exc).__name__, exc,
            )

    combined = combined.sort_values(["metric", "date"])
    combined.to_csv(out_path, index=False)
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
