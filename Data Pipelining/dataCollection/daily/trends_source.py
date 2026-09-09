"""
Trends Source: Google Trending Searches (public RSS feed)
--------------------------------------------------------------

Fetches the day's top trending Google searches, VADER-scored, as their
own standalone daily snapshot — NOT tied to any specific artist or
track. A general "what is the public searching for today" signal.

READ THIS FIRST:
  - pytrends' `trending_searches()` / `today_searches()` /
    `realtime_trending_searches()` methods all point at Google
    endpoints that are now genuinely DEAD as of July 2026 — confirmed
    via direct curl against the underlying URLs (HTTP 404, not a rate
    limit or auth issue). Google removed the internal
    hottrends/dailytrends/realtimetrends endpoints pytrends was
    scraping. This module does NOT use pytrends at all — it hits
    Google's still-live PUBLIC daily-trends RSS feed instead
    (https://trends.google.com/trending/rss), a separate, older,
    documented product. No API key needed.
  - "Top 50" is aspirational: this RSS feed for a single country
    typically returns on the order of 10-20 items, not 50 — confirmed
    live (10 items for geo=US on a recent run). That's a hard ceiling
    in what Google publishes here, not a bug in this module. We return
    whatever's available, capped at `limit`, and log the actual count.
  - Each trending term by itself is just 1-3 words ("son heung-min")
    with essentially no sentiment signal. Google's feed attaches a
    handful of related-news-article titles per term, though — we join
    those together as the term's "description" and VADER-score
    term + related titles combined, so the scorer has real text to
    work with instead of a bare name.
  - There is no per-term "join key" back to specific Spotify tracks —
    this is a deliberate design choice (see build_dataset.py's
    docstring): each source produces an independent daily snapshot, not
    a per-track enrichment column.

Setup:
    pip install requests   (already a dependency)
    No API key needed — this hits a public, unauthenticated feed.

    Run standalone: python -m dataCollection.daily.trends_source   (from the repo
    root — this module uses package-relative imports)
"""

from __future__ import annotations

import csv
import datetime as dt
import logging
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

from ..helpers.sentiment import score_text
from ..paths import DATA_DIR

log = logging.getLogger(__name__)

TRENDING_RSS_URL = "https://trends.google.com/trending/rss"
RSS_NAMESPACES = {"ht": "https://trends.google.com/trending/rss"}


def fetch_top_trends(limit: int = 50, geo: str = "US") -> list[dict]:
    """
    Fetches Google's public daily trending-searches RSS feed for `geo`
    and returns up to `limit` items, ranked in the feed's own order,
    each VADER-scored on the trending term plus its related-article
    titles.

    Returns an empty list (logged, not raised) if the feed is
    unreachable or unparseable — this is a whole-snapshot fetch, not a
    per-item lookup, so there's no per-row fallback: either the feed
    works, or this run has no trends data for today.
    """
    try:
        resp = requests.get(TRENDING_RSS_URL, params={"geo": geo}, timeout=15)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except (requests.RequestException, ET.ParseError) as exc:
        log.warning("Google Trends RSS fetch/parse failed: %s", exc)
        return []

    items = root.findall(".//item")
    if not items:
        log.warning("Google Trends RSS feed returned 0 items.")
        return []

    if len(items) < limit:
        log.info(
            "Google Trends RSS only has %d items today (requested up to "
            "%d) — that's the feed's actual size, not a parsing failure.",
            len(items),
            limit,
        )

    results = []
    for rank, item in enumerate(items[:limit], start=1):
        term = (item.findtext("title") or "").strip()
        approx_traffic = (
            item.findtext("ht:approx_traffic", namespaces=RSS_NAMESPACES) or ""
        ).strip()
        pub_date_raw = (item.findtext("pubDate") or "").strip()
        try:
            published_at = (
                parsedate_to_datetime(pub_date_raw).isoformat()
                if pub_date_raw
                else None
            )
        except (TypeError, ValueError):
            published_at = None

        related_titles = [
            (
                news_item.findtext(
                    "ht:news_item_title", namespaces=RSS_NAMESPACES
                )
                or ""
            ).strip()
            for news_item in item.findall("ht:news_item", RSS_NAMESPACES)
        ]
        related_titles = [t for t in related_titles if t]

        combined_text = " ".join([term, *related_titles]).strip()
        sentiment = score_text(combined_text)

        results.append(
            {
                "rank": rank,
                "term": term,
                "approx_traffic": approx_traffic or None,
                "published_at": published_at,
                "related_article_count": len(related_titles),
                "related_article_titles": " | ".join(related_titles) or None,
                **sentiment,
            }
        )

    return results


def save_to_csv(trends: list[dict], output_dir: str | Path = DATA_DIR) -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    out_path = Path(output_dir) / f"trends_top_{today}.csv"

    fieldnames = [
        "rank",
        "term",
        "approx_traffic",
        "published_at",
        "related_article_count",
        "related_article_titles",
        "sentiment_compound",
        "sentiment_pos",
        "sentiment_neu",
        "sentiment_neg",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trends)

    return out_path


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    trends = fetch_top_trends(limit=50)
    out_path = save_to_csv(trends)
    log.info("Saved %d rows to %s", len(trends), out_path)


if __name__ == "__main__":
    main()
