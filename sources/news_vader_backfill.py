"""
News VADER Backfill: Historical GDELT Article Titles, VADER-Scored
------------------------------------------------------------------------

One-time (or occasional) HISTORICAL backfill for a VADER-scored news
signal to sit alongside news_backfill.py's tone/volume timeline —
that script pulls GDELT's own pre-aggregated daily tone score (a
different instrument, different scale), while this one pulls actual
article TITLES via GDELT's `mode=artlist` and scores them with the
same VADER lexicon used by the live pipeline (sources/sentiment.py),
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
    250 records PER REQUEST, so unlike news_backfill.py's one-
    request-per-YEAR chunking, this needs much finer-grained (weekly)
    requests to get a meaningful daily-headline-count sample per
    period — roughly 52x more requests per year of coverage than the
    tone/volume backfill.
  - GRANULARITY IS WEEKLY, NOT DAILY, ON PURPOSE — a deliberate
    scope-reduction given GDELT's already-documented severe rate
    limiting (see news_backfill.py's docstring: 429s persisting 10+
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

    Run standalone (from the repo root): python -m sources.news_vader_backfill
    Optional: --start YYYY-MM-DD --end YYYY-MM-DD
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import logging
import time
from pathlib import Path

import pandas as pd
import requests

from .sentiment import score_text

log = logging.getLogger(__name__)

GDELT_DOC_API_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_QUERY = "sourcecountry:US"
DEFAULT_START = dt.date(2023, 5, 18)
MAX_RECORDS = 50  # matches news_source.py's live top-headlines sample size

GDELT_REQUEST_DELAY_SECONDS = 30.0
MAX_RETRIES = 3
BACKOFF_SECONDS = 90.0  # multiplied by (attempt + 1) on each retry

CHECKPOINT_PATH = Path("data") / ".news_vader_backfill_checkpoint.csv"
OUTPUT_PATH = Path("data") / "news_vader_historical_weekly.csv"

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


def _load_checkpoint() -> dict[str, dict]:
    if not CHECKPOINT_PATH.exists():
        return {}
    df = pd.read_csv(CHECKPOINT_PATH)
    return {row["week_start"]: row.to_dict() for _, row in df.iterrows()}


def _append_checkpoint(row: dict) -> None:
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new = not CHECKPOINT_PATH.exists()
    with open(CHECKPOINT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def backfill_all(start: dt.date = DEFAULT_START, end: dt.date | None = None) -> pd.DataFrame:
    weeks = generate_week_starts(start, end)
    done_weeks = _load_checkpoint()
    remaining = [w for w in weeks if w.isoformat() not in done_weeks]

    log.info(
        "%d weeks total, %d already checkpointed, %d remaining (%s to %s)",
        len(weeks),
        len(done_weeks),
        len(remaining),
        start,
        end or dt.date.today(),
    )

    for i, week_start in enumerate(remaining, start=1):
        log.info("[%d/%d] Fetching week of %s", i, len(remaining), week_start)
        articles = fetch_week_articles(week_start)
        if articles is None:
            log.warning("Skipping week of %s — fetch failed after retries.", week_start)
        else:
            row = summarize_week(week_start, articles)
            _append_checkpoint(row)
            done_weeks[row["week_start"]] = row
            log.info("  scored %d articles", row["article_count"])

        if i < len(remaining):
            time.sleep(GDELT_REQUEST_DELAY_SECONDS)

    all_rows = [done_weeks[w.isoformat()] for w in weeks if w.isoformat() in done_weeks]
    return pd.DataFrame(all_rows, columns=FIELDNAMES).sort_values("week_start")


def save_to_csv(df: pd.DataFrame) -> Path:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    return OUTPUT_PATH


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=dt.date.fromisoformat, default=DEFAULT_START)
    parser.add_argument("--end", type=dt.date.fromisoformat, default=None)
    args = parser.parse_args()

    df = backfill_all(args.start, args.end)
    out_path = save_to_csv(df)
    log.info("Saved %d weekly rows to %s", len(df), out_path)


if __name__ == "__main__":
    main()
