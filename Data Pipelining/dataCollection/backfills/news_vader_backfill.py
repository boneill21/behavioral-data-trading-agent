"""
News VADER Backfill: Historical GDELT Article Titles, VADER-Scored
------------------------------------------------------------------------

One-time (or occasional) HISTORICAL backfill for a VADER-scored news
signal to sit alongside the GDELT tone/volume timeline —
that script pulls GDELT's own pre-aggregated daily tone score (a
different instrument, different scale), while this one pulls actual
article TITLES via GDELT's `mode=artlist` and scores them with the
same VADER lexicon used by the live pipeline (dataCollection/helpers/sentiment.py),
so this is directly comparable to data/features/news_daily.csv's
vader_* columns rather than being a third, incomparable metric.

READ THIS FIRST:
  - WHY NOT APITube (news_source.py's live source)? Its
    top-headlines endpoint is live/"right now" only — no historical
    date-range parameter on the plan this project uses. GDELT's DOC
    API is the only broad, unauthenticated, historically-queryable
    news source already integrated here.
  - `mode=artlist` returns actual article rows (title, url, domain,
    seendate) instead of a pre-aggregated score — that's the whole
    point (lets us VADER-score title text ourselves) but it caps at
    250 records PER REQUEST, so unlike the old DOC-API collector's one-
    request-per-YEAR chunking, this needs much finer-grained (weekly)
    requests to get a meaningful daily-headline-count sample per
    period — roughly 52x more requests per year of coverage than the
    tone/volume backfill.
  - GRANULARITY IS WEEKLY, NOT DAILY, ON PURPOSE — a deliberate
    scope-reduction given GDELT's already-documented severe rate
    limiting (that collector saw 429s persisting 10+
    minutes regardless of spacing). Daily resolution would mean ~365
    requests/year; weekly cuts that to ~52/year, at the cost of
    resolution — consistent with this project's general policy of
    accepting coarser cadence over an infeasible collection scheme
    (same tradeoff already made for older Google Trends data).
  - ONLY TITLES are scored — GDELT's artlist mode does not return
    article bodies or descriptions (unlike APITube), so this signal
    is somewhat noisier than the live vader_* columns, which score
    title+description. Documented, not fixed — full article text
    isn't available at scale without scraping every URL, which is out
    of scope.
  - SCOPE: starts at 2023-05-18 (this project's Spotify coverage
    start) by default, not GDELT's full 2015-02-19 launch date — the
    user explicitly asked to prioritize the window that actually
    overlaps Spotify data first, and revisit earlier years later once
    GDELT's rate limiting cools down. Pass --start to override.
  - BUILT FOR SHORT, REPEATED, SCHEDULED RUNS. GDELT rate-limits this
    endpoint hard enough that a long single run is mostly backoff, so
    `--max-weeks` / `--max-minutes` bound one run and the next picks up
    exactly where it stopped. The output file is rewritten after EVERY
    successful week (not at the end of the run), and SIGINT/SIGTERM
    stop at the next safe point, so a killed, timed-out or
    rate-limited run never loses fetched data. Prior progress is read
    from the committed OUTPUT as well as the local checkpoint, so a
    fresh clone or CI runner does not re-fetch weeks already in the
    repo.
  - RESUMABLE: checkpoints to
    data/.news_vader_backfill_checkpoint.csv after every week,
    reloaded on startup so a crash/lockout/Ctrl-C doesn't lose
    completed weeks — same pattern as spotify_backfill.py's
    checkpointing, for the same reason (this WILL get rate-limited on
    a run this long).
  - QUERY/SORT: `sourcecountry:US`, `sort=HybridRel` (GDELT's
    "relevance" ranking) to approximate "top" stories for the week,
    matching this project's general "top headlines" framing rather
    than pure recency or pure negativity/positivity.

Output: data/news_vader_historical_weekly.csv — one row per week
(week_start = Monday), columns: week_start, article_count,
sentiment_compound_mean, sentiment_pos_mean, sentiment_neu_mean,
sentiment_neg_mean, negative_share, positive_share. Rewritten in full
from the checkpoint each run.

Setup:
    pip install requests pandas vaderSentiment   (already dependencies)
    No API key needed — GDELT's DOC API is public/unauthenticated.

    Run standalone (from "Data Pipelining/"): python -m dataCollection.backfills.news_vader_backfill
    Optional: --start YYYY-MM-DD --end YYYY-MM-DD
"""

from __future__ import annotations

import argparse
import csv
import signal
import datetime as dt
import logging
import time
from pathlib import Path

import pandas as pd
import requests

from ..helpers.sentiment import score_text
from ..paths import DATA_DIR

log = logging.getLogger(__name__)

GDELT_DOC_API_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_QUERY = "sourcecountry:US"
# Aligned with the first week of data/sentiment_proxies_weekly.csv
# (week_ending 2021-08-08 => week starting 2021-08-02) so this series and
# the mood proxies cover the same span. Was 2023-05-18, which merely
# matched Spotify's first snapshot and left ~92 weeks of mood-proxy
# history without a matching news signal.
DEFAULT_START = dt.date(2021, 8, 2)
MAX_RECORDS = 50  # matches news_source.py's live top-headlines sample size

GDELT_REQUEST_DELAY_SECONDS = 30.0
MAX_RETRIES = 3
BACKOFF_SECONDS = 90.0  # multiplied by (attempt + 1) on each retry

# Set by SIGINT/SIGTERM so a bounded or interrupted run stops at the next
# safe point with everything already on disk (see module docstring).
_STOP_REQUESTED = False

CHECKPOINT_PATH = DATA_DIR / ".news_vader_backfill_checkpoint.csv"
OUTPUT_PATH = DATA_DIR / "news_vader_historical_weekly.csv"

FIELDNAMES = [
    "week_start",
    "article_count",
    "sentiment_compound_mean",
    "sentiment_pos_mean",
    "sentiment_neu_mean",
    "sentiment_neg_mean",
    "negative_share",
    "positive_share",
]


def generate_week_starts(start: dt.date, end: dt.date | None = None) -> list[dt.date]:
    """Mondays from `start`'s week through `end`'s week (today by default)."""
    end = end or dt.date.today()
    first_monday = start - dt.timedelta(days=start.weekday())
    weeks = []
    week_start = first_monday
    while week_start <= end:
        weeks.append(week_start)
        week_start += dt.timedelta(days=7)
    return weeks


def fetch_week_articles(week_start: dt.date, query: str = GDELT_QUERY) -> list[dict] | None:
    """
    Fetches up to MAX_RECORDS article titles for [week_start,
    week_start+6] via GDELT's artlist mode. Returns None (logged, not
    raised) if the request fails even after retrying.
    """
    week_end = week_start + dt.timedelta(days=6)
    params = {
        "query": query,
        "mode": "artlist",
        "format": "json",
        "maxrecords": MAX_RECORDS,
        "sort": "HybridRel",
        "startdatetime": week_start.strftime("%Y%m%d000000"),
        "enddatetime": week_end.strftime("%Y%m%d235959"),
    }

    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = requests.get(GDELT_DOC_API_URL, params=params, timeout=30)

            if resp.status_code == 429:
                wait = BACKOFF_SECONDS * (attempt + 1)
                log.warning(
                    "GDELT rate-limited on artlist %s..%s (attempt %d/%d), waiting %.0fs",
                    week_start,
                    week_end,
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
                "GDELT artlist fetch failed for %s..%s (attempt %d/%d): %s",
                week_start,
                week_end,
                attempt + 1,
                MAX_RETRIES + 1,
                exc,
            )
            if attempt < MAX_RETRIES:
                time.sleep(BACKOFF_SECONDS)
            continue

        return payload.get("articles") or []

    return None


def summarize_week(week_start: dt.date, articles: list[dict]) -> dict:
    scored = [score_text(a.get("title")) for a in articles]
    scored = [s for s in scored if s["sentiment_compound"] is not None]

    if not scored:
        return {
            "week_start": week_start.isoformat(),
            "article_count": 0,
            "sentiment_compound_mean": None,
            "sentiment_pos_mean": None,
            "sentiment_neu_mean": None,
            "sentiment_neg_mean": None,
            "negative_share": None,
            "positive_share": None,
        }

    compounds = [s["sentiment_compound"] for s in scored]
    n = len(compounds)
    return {
        "week_start": week_start.isoformat(),
        "article_count": n,
        "sentiment_compound_mean": round(sum(compounds) / n, 4),
        "sentiment_pos_mean": round(sum(s["sentiment_pos"] for s in scored) / n, 4),
        "sentiment_neu_mean": round(sum(s["sentiment_neu"] for s in scored) / n, 4),
        "sentiment_neg_mean": round(sum(s["sentiment_neg"] for s in scored) / n, 4),
        "negative_share": round(sum(1 for c in compounds if c < -0.05) / n, 4),
        "positive_share": round(sum(1 for c in compounds if c > 0.05) / n, 4),
    }


def _request_stop(signum, _frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    log.warning(
        "Signal %s received — finishing the current week, then stopping. "
        "All completed weeks are already saved; re-run to resume.", signum,
    )


def _interruptible_sleep(seconds: float) -> None:
    """time.sleep() that notices a stop request. Python retries sleep()
    after a signal handler returns (PEP 475), so a plain sleep would make
    the process sit through a 270s rate-limit backoff before reacting."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not _STOP_REQUESTED:
        time.sleep(min(1.0, deadline - time.monotonic()))


def _load_completed() -> dict[str, dict]:
    """
    Every week already fetched, read from BOTH the local checkpoint and
    the committed output file.

    Reading the OUTPUT too is what makes this safe to schedule: the
    checkpoint is gitignored working state, so a fresh clone, a new
    machine, or a CI runner has no checkpoint and would otherwise
    re-fetch weeks that are already in the committed
    news_vader_historical_weekly.csv — burning the GDELT rate limit on
    data we already have.
    """
    completed: dict[str, dict] = {}
    for path in (OUTPUT_PATH, CHECKPOINT_PATH):
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            log.warning("Could not read prior state from %s (%s) — ignoring it.",
                        path, exc)
            continue
        for _, row in df.iterrows():
            completed[str(row["week_start"])] = row.to_dict()
    return completed


def _write_output(completed: dict[str, dict]) -> None:
    """Rewrites the output file from all completed weeks. Called after
    EVERY successful week, not just at the end of a run — an interrupted
    or rate-limited run must still leave a usable, up-to-date artifact."""
    if not completed:
        return
    frame = pd.DataFrame(list(completed.values()), columns=FIELDNAMES)
    frame = frame.sort_values("week_start")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_PATH, index=False)


def _append_checkpoint(row: dict) -> None:
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new = not CHECKPOINT_PATH.exists()
    with open(CHECKPOINT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def backfill_all(
    start: dt.date = DEFAULT_START,
    end: dt.date | None = None,
    max_weeks: int | None = None,
    max_minutes: float | None = None,
) -> pd.DataFrame:
    """
    Fetches as many outstanding weeks as the budget allows, saving after
    each one, and returns every completed week (including those done by
    earlier runs).

    `max_weeks`/`max_minutes` bound a single run so this can be scheduled
    in small slices rather than run for hours — GDELT's rate limiting
    makes a long single run mostly retries anyway. Whatever the budget,
    progress is durable: no work is repeated on the next run.
    """
    weeks = generate_week_starts(start, end)
    completed = _load_completed()
    remaining = [w for w in weeks if w.isoformat() not in completed]
    if max_weeks is not None:
        remaining = remaining[:max_weeks]

    log.info(
        "%d weeks in range, %d already done, %d to attempt this run (%s to %s)%s",
        len(weeks), len(completed), len(remaining), start,
        end or dt.date.today(),
        f", time budget {max_minutes:g} min" if max_minutes else "",
    )

    # Materialize whatever is already known BEFORE fetching anything.
    # Otherwise a run that fetches nothing (entirely possible — GDELT can
    # rate-limit every attempt) leaves the output file absent even though
    # completed weeks exist in the gitignored checkpoint.
    _write_output(completed)

    deadline = time.monotonic() + max_minutes * 60 if max_minutes else None
    fetched = failed = 0

    for i, week_start in enumerate(remaining, start=1):
        if _STOP_REQUESTED:
            log.warning("Stopping early at request — %d week(s) not attempted.",
                        len(remaining) - i + 1)
            break
        if deadline is not None and time.monotonic() >= deadline:
            log.info("Time budget reached — %d week(s) left for the next run.",
                     len(remaining) - i + 1)
            break

        log.info("[%d/%d] Fetching week of %s", i, len(remaining), week_start)
        articles = fetch_week_articles(week_start)
        if articles is None:
            failed += 1
            log.warning("Skipping week of %s — fetch failed after retries.", week_start)
        else:
            row = summarize_week(week_start, articles)
            _append_checkpoint(row)
            completed[row["week_start"]] = row
            # Save NOW, not at the end of the run — see _write_output().
            _write_output(completed)
            fetched += 1
            log.info("  scored %d articles (saved)", row["article_count"])

        if i < len(remaining):
            _interruptible_sleep(GDELT_REQUEST_DELAY_SECONDS)

    still_missing = len([w for w in weeks if w.isoformat() not in completed])
    log.info(
        "Run finished: %d fetched, %d failed, %d of %d weeks still missing overall",
        fetched, failed, still_missing, len(weeks),
    )

    all_rows = [completed[w.isoformat()] for w in weeks if w.isoformat() in completed]
    return pd.DataFrame(all_rows, columns=FIELDNAMES).sort_values("week_start")


def save_to_csv(df: pd.DataFrame) -> Path:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    return OUTPUT_PATH


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="Historical GDELT article titles, VADER-scored. Resumable "
                    "and safe to run in short scheduled slices."
    )
    parser.add_argument("--start", type=dt.date.fromisoformat, default=DEFAULT_START)
    parser.add_argument("--end", type=dt.date.fromisoformat, default=None)
    parser.add_argument("--max-weeks", type=int, default=None,
                        help="Stop after this many weeks in one run.")
    parser.add_argument("--max-minutes", type=float, default=None,
                        help="Stop after roughly this long in one run.")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)

    df = backfill_all(args.start, args.end, args.max_weeks, args.max_minutes)
    out_path = save_to_csv(df)
    log.info("Saved %d weekly rows to %s", len(df), out_path)


if __name__ == "__main__":
    main()
