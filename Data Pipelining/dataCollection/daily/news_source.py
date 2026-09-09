"""
News Source: APITube.io Top Headlines
------------------------------------------

Fetches the day's top general news headlines, VADER-scored (plus
APITube's own provider-side sentiment), as their own standalone daily
snapshot — NOT filtered to music/artist/track mentions at all. A broad
"what's in the news today" / public-mood signal.

READ THIS FIRST:
  - Uses APITube's /v1/news/top-headlines endpoint — confirmed live and
    working July 2026, returns 50 articles in a single request via
    per_page=50. This is deliberately NOT /v1/news/everything with a
    keyword/artist search filter — no query term at all.
  - Deliberately unscoped by category (no politics/sports/business/
    entertainment filter) — "top headlines" means whatever APITube's
    own prominence ranking surfaces for the day, across all topics.
  - Confirmed response shape (live-tested): top-level "results" list;
    each article has title, description, published_at, href,
    source.domain, and a provider-computed
    sentiment.overall.{score,polarity}.
  - We compute BOTH: VADER on title+description (via sentiment.py, so
    every source in this pipeline has a comparable scorer) AND keep
    APITube's own provider_sentiment_score side by side — a
    general-purpose lexicon scorer and a provider that scored the FULL
    article body can and do disagree; both are kept for comparison.
    APITube's own sentiment.overall.polarity is NOT kept separately —
    confirmed live it's just a bucketed version of score (roughly
    score < -0.03 -> negative, > 0.03 -> positive, else neutral), a
    redundant derived column any modeling step can recompute from
    provider_sentiment_score if it wants that bucketing.
  - Confirmed live: on a free/trial plan, content fields (description,
    body, source domain) are truncated with a trailing
    "[Upgrade subscription plan]" marker — titles are NOT truncated.
    VADER scoring still works fine on the truncated text; just be aware
    description text may be partial.
  - No per-item join key back to specific Spotify tracks — deliberate,
    see build_dataset.py's docstring: each source is an independent
    daily snapshot, not a per-track enrichment column.

Setup:
    pip install requests   (already a dependency)
    Get a free API key at https://apitube.io, then add to your .env:
        APITUBE_API_KEY=your_key_here

    Run standalone: python -m dataCollection.daily.news_source   (from "Data Pipelining/"
    — this module uses package-relative imports)
"""

from __future__ import annotations

import csv
import datetime as dt
import logging
import os
import time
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

APITUBE_TOP_HEADLINES_URL = "https://api.apitube.io/v1/news/top-headlines"
MAX_RETRY_AFTER_SECONDS = 15


def fetch_top_news(limit: int = 50, api_key: str | None = None) -> list[dict]:
    """
    Fetches APITube's top headlines (general, unscoped) and returns up
    to `limit` items, ranked in APITube's own prominence order, each
    VADER-scored on title+description alongside APITube's own
    provider-side sentiment.

    Returns an empty list (logged, not raised) if no API key is set or
    the request fails — this is a whole-snapshot fetch, not a per-row
    lookup, so there's no per-row fallback the old per-artist design had.
    """
    api_key = api_key or os.environ.get("APITUBE_API_KEY")
    if not api_key:
        log.info("APITUBE_API_KEY not set — skipping news fetch.")
        return []

    request_kwargs = dict(
        url=APITUBE_TOP_HEADLINES_URL,
        headers={"X-API-Key": api_key},
        params={"language.code": "en", "per_page": limit},
        timeout=20,
    )

    try:
        resp = requests.get(**request_kwargs)

        if resp.status_code in (401, 403):
            log.warning(
                "APITube auth rejected (status %d) — check APITUBE_API_KEY.",
                resp.status_code,
            )
            return []

        if resp.status_code == 429:
            # Capped: confirmed live in spotify_backfill.py that blindly
            # honoring a server-sent Retry-After can mean sleeping for
            # HOURS (Spotify sent 55441s once its rate limit kicked in) —
            # never trust that header's scale without an upper bound.
            retry_after = min(int(resp.headers.get("Retry-After", 5)), MAX_RETRY_AFTER_SECONDS)
            log.warning(
                "APITube rate-limited, waiting %ss before retrying once.",
                retry_after,
            )
            time.sleep(retry_after)
            resp = requests.get(**request_kwargs)
            if resp.status_code == 429:
                log.warning(
                    "APITube still rate-limited after retry, giving up for "
                    "this run."
                )
                return []

        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        log.warning("APITube top-headlines fetch failed: %s", exc)
        return []

    articles = payload.get("results") or []
    if not articles:
        log.warning("APITube top-headlines returned 0 articles.")
        return []

    if len(articles) < limit:
        log.info(
            "APITube returned %d articles (requested up to %d).",
            len(articles),
            limit,
        )

    results = []
    for rank, article in enumerate(articles[:limit], start=1):
        title = article.get("title") or ""
        description = article.get("description") or ""
        sentiment_overall = (article.get("sentiment") or {}).get("overall") or {}
        source = article.get("source") or {}

        vader = score_text(f"{title}. {description}".strip())

        results.append(
            {
                "rank": rank,
                "title": title,
                "description": description,
                "url": article.get("href"),
                "published_at": article.get("published_at"),
                "source_domain": source.get("domain"),
                "provider_sentiment_score": sentiment_overall.get("score"),
                **vader,
            }
        )

    return results


def save_to_csv(articles: list[dict], output_dir: str | Path = DATA_DIR) -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    out_path = Path(output_dir) / f"news_top_{today}.csv"

    fieldnames = [
        "rank",
        "title",
        "description",
        "url",
        "published_at",
        "source_domain",
        "provider_sentiment_score",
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
    articles = fetch_top_news(limit=50)
    out_path = save_to_csv(articles)
    log.info("Saved %d rows to %s", len(articles), out_path)


if __name__ == "__main__":
    main()
