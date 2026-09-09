"""
Financial News Source: marketaux Top Market News
-------------------------------------------------------

Fetches the day's top general financial/market news, VADER-scored (plus
marketaux's own per-entity sentiment where present), as its own
standalone daily snapshot — NOT filtered to any specific artist,
symbol, or search term. A general "what's moving markets today" signal.

READ THIS FIRST:
  - Uses marketaux's /news/all endpoint with NO `search` filter — just
    the day's general top financial news feed in marketaux's own
    default order.
  - CONFIRMED live (July 2026): the free-tier plan caps the ARTICLES
    RETURNED PER REQUEST to ~3, regardless of the `limit` value sent —
    `meta.found` reports the true total match count, but the actual
    `data` array you get back stays small. This module does NOT
    paginate to accumulate more: reaching 50 items that way would cost
    ~17 requests per run, which risks burning through the free tier's
    separate DAILY quota (see next point) just to backfill one source.
    It makes exactly ONE request per run and returns whatever that plan
    tier hands back, honestly labeled with the true row count.
  - CONFIRMED live: the free tier also enforces a DAILY usage quota,
    independent of the per-minute 429 rate limit — once exhausted,
    every request returns HTTP 402 with body
    {"error": {"code": "usage_limit_reached"}} until it resets. Handled
    here as its own status (distinct from auth_error/rate_limited),
    logged clearly rather than silently returning nothing.
  - Given the above, expect this source's CSV to have far fewer than
    50 rows most days on a free plan — that's an honest reflection of
    the plan tier, not a bug in this module. Upgrading the marketaux
    plan (which should raise both the per-request cap and the daily
    quota) is the direct fix if you need closer to the full 50.
  - No per-item join key back to specific Spotify tracks — deliberate,
    see build_dataset.py's docstring: each source is an independent
    daily snapshot, not a per-track enrichment column.

Setup:
    pip install requests   (already a dependency)
    Get a free API key at https://www.marketaux.com, then add to your .env:
        MARKETAUX_API_KEY=your_key_here

    Run standalone: python -m dataCollection.daily.finance_news_source   (from
    "Data Pipelining/" — this module uses package-relative imports)
"""

from __future__ import annotations

import csv
import datetime as dt
import logging
import os
from pathlib import Path

import requests

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from ..helpers.sentiment import score_text
from ..paths import DATA_DIR

log = logging.getLogger(__name__)

MARKETAUX_NEWS_URL = "https://api.marketaux.com/v1/news/all"


def fetch_top_finance_news(limit: int = 50, api_token: str | None = None) -> list[dict]:
    """
    Fetches marketaux's general top financial news (no search filter)
    and returns up to `limit` items — in practice usually far fewer on
    a free-tier plan (see module docstring). Each item is VADER-scored
    on title+description, alongside marketaux's own per-entity
    sentiment averaged across whatever entities that article mentions.

    Returns an empty list (logged, not raised) if no API token is set,
    the request fails, or the account's daily quota is exhausted (402).
    """
    api_token = api_token or os.environ.get("MARKETAUX_API_KEY")
    if not api_token:
        log.info("MARKETAUX_API_KEY not set — skipping financial news fetch.")
        return []

    try:
        resp = requests.get(
            MARKETAUX_NEWS_URL,
            params={"api_token": api_token, "language": "en", "limit": limit},
            timeout=15,
        )

        if resp.status_code in (401, 403):
            log.warning(
                "marketaux auth rejected (status %d) — check MARKETAUX_API_KEY.",
                resp.status_code,
            )
            return []

        if resp.status_code == 402:
            log.warning(
                "marketaux daily usage quota exhausted (HTTP 402) — try "
                "again after it resets."
            )
            return []

        if resp.status_code == 429:
            log.warning("marketaux rate-limited, skipping this run.")
            return []

        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        log.warning("marketaux top-news fetch failed: %s", exc)
        return []

    articles = payload.get("data") or []
    meta = payload.get("meta") or {}
    if not articles:
        log.warning("marketaux returned 0 articles (meta: %s).", meta)
        return []

    if len(articles) < limit:
        log.info(
            "marketaux returned %d articles this request (meta.found=%s, "
            "requested up to %d) — likely a free-tier per-request page "
            "cap, see module docstring.",
            len(articles),
            meta.get("found"),
            limit,
        )

    results = []
    for rank, article in enumerate(articles[:limit], start=1):
        title = article.get("title") or ""
        description = article.get("description") or article.get("snippet") or ""
        vader = score_text(f"{title}. {description}".strip())

        # marketaux nests sentiment per-entity, not at the article level.
        # Different doc sources disagree on the exact key name
        # ("sentiment_score" vs "score") so we check both defensively.
        entities = article.get("entities") or []
        entity_scores = [
            e.get("sentiment_score", e.get("score"))
            for e in entities
            if e.get("sentiment_score", e.get("score")) is not None
        ]
        provider_sentiment_avg = (
            round(sum(entity_scores) / len(entity_scores), 4)
            if entity_scores
            else None
        )

        results.append(
            {
                "rank": rank,
                "title": title,
                "description": description,
                "url": article.get("url"),
                "published_at": article.get("published_at"),
                "source": article.get("source"),
                "entity_count": len(entities),
                "provider_sentiment_avg": provider_sentiment_avg,
                **vader,
            }
        )

    return results


def save_to_csv(articles: list[dict], output_dir: str | Path = DATA_DIR) -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    out_path = Path(output_dir) / f"finance_news_top_{today}.csv"

    fieldnames = [
        "rank",
        "title",
        "description",
        "url",
        "published_at",
        "source",
        "entity_count",
        "provider_sentiment_avg",
        "sentiment_compound",
        "sentiment_pos",
        "sentiment_neu",
        "sentiment_neg",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(articles)

    return out_path


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    articles = fetch_top_finance_news(limit=50)
    out_path = save_to_csv(articles)
    log.info("Saved %d rows to %s", len(articles), out_path)


if __name__ == "__main__":
    main()
