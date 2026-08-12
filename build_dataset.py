"""
build_dataset.py — Daily Snapshot Orchestrator
----------------------------------------------------

Runs every data source and lets each one save its OWN CSV — there is
NO cross-source joining. Each source answers a different question:
  - Spotify Top 50 (US + World):    what songs are popular, TODAY
  - Google Trends top searches:     what's trending in search, TODAY
  - APITube top headlines:          what's in the news, TODAY
  - marketaux top financial news:   what's moving markets, TODAY
  - YouTube most-popular chart:     what's trending in video, TODAY
  - Reddit r/all top posts:         what's trending in social, TODAY
  - Sentiment proxies (Fear-Greed): weekly economic-mood indices from
                                     fixed keyword baskets, updated
                                     going back ~5 years

None of these are filtered to specific artists/tracks — deliberately.
The goal is independent snapshots/series that can be compared/
correlated later (e.g. "was overall news sentiment negative on days
the chart moved a lot," or "did the Fear-Greed ratio predict a chart
mood shift"), not a "this artist's press" column bolted onto each
track row. (An earlier version of this pipeline did per-artist
enrichment; it was replaced with this design because per-artist
queries for "top news"/"top searches" don't actually answer that
question — they answer a narrower one about press coverage of specific
people, which wasn't the goal.)

Most sources are daily SNAPSHOTS (one dated CSV per day). The
sentiment-proxies source is different — it's an ongoing weekly TIME
SERIES, rewritten in full each run rather than appended as a new dated
file, since "today's snapshot" isn't a meaningful unit for a multi-year
weekly index. See sources/sentiment_proxies_source.py's docstring for
why.

This is the ONLY script that sequences sources. All source modules
live in the sources/ package (see sources/__init__.py — plain package,
no re-exports) and each exposes:
  - a `fetch_*(limit, ...)` function returning a list[dict]
  - a `save_to_csv(items, output_dir)` function writing that source's
    own dated CSV
Source modules know nothing about each other or about one another's
output — see each module's own docstring for its specific caveats.
Modules within sources/ import each other via package-relative imports
(`from .sentiment import ...`), so run them standalone with
`python -m sources.<module>` from the repo root, not
`python sources/<module>.py`.

Source modules (all under sources/):
  - spotify_source.py            Spotify Top 50 chart (US + World) — LIVE
  - trends_source.py             Google Trends top searches (public RSS) — LIVE
  - news_source.py               APITube top headlines — LIVE
  - finance_news_source.py       marketaux top financial news — LIVE
  - youtube_source.py            YouTube most-popular chart — LIVE
  - social_source.py             Reddit r/all top posts (Twitter/X
                                  excluded — its API has no viable free
                                  tier since 2023, see the module
                                  docstring) — LIVE
  - sentiment_proxies_source.py  7 economic/behavioral mood indices
                                  (Fear-Greed, Fat/Sugar, Escapism,
                                  Dating Isolation, Family Confidence,
                                  Wedding Confidence, Fitness Shift)
                                  + 4 cross-feature composites — LIVE
  - sentiment.py                 Shared VADER wrapper used by news/
                                  finance_news/trends/youtube/social
                                  (NOT used by sentiment_proxies_source.py,
                                  which scores search-interest numbers,
                                  not text)
  - chart_source.py, feature_estimation.py   used internally by
                                  spotify_source.py, not run directly

Setup:
    Same as sources/spotify_source.py, plus:
        pip install vaderSentiment pytrends pandas
    Get free API keys and add to your .env:
        APITUBE_API_KEY=...        https://apitube.io
        MARKETAUX_API_KEY=...      https://www.marketaux.com
        YOUTUBE_API_KEY=...        https://console.cloud.google.com/apis/credentials
        REDDIT_CLIENT_ID=...       https://www.reddit.com/prefs/apps
        REDDIT_CLIENT_SECRET=...   https://www.reddit.com/prefs/apps

    python build_dataset.py   (run from the repo root)

Output (all in data/):
    top50_YYYY-MM-DD.csv               (from sources/spotify_source.py, daily)
    trends_top_YYYY-MM-DD.csv          (daily)
    news_top_YYYY-MM-DD.csv            (daily)
    finance_news_top_YYYY-MM-DD.csv    (daily)
    youtube_top_YYYY-MM-DD.csv         (daily)
    social_top_YYYY-MM-DD.csv          (daily)
    sentiment_proxies_weekly.csv       (ongoing time series, rewritten
                                         each run — not dated)
"""

from __future__ import annotations

import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from sources import (
    finance_news_source,
    news_source,
    sentiment_proxies_source,
    social_source,
    spotify_source,
    trends_source,
    youtube_source,
)

log = logging.getLogger(__name__)


def _run_source(name: str, fetch_fn, save_fn):
    """
    Runs one source's fetch -> save pipeline and logs how it went.
    Deliberately lets exceptions propagate to the caller — each source
    module already catches its OWN expected failure modes (missing key,
    rate limit, network error) internally and returns an empty list
    rather than raising, so an exception surfacing here means a genuine
    bug in that module, not an expected API hiccup.
    """
    start = time.monotonic()
    items = fetch_fn()
    out_path = save_fn(items)
    elapsed = time.monotonic() - start
    log.info(
        "Source '%s': saved %d rows to %s (%.1fs)", name, len(items), out_path, elapsed
    )
    return out_path


def build_dataset(
    client_id: str,
    client_secret: str,
    genius_token: str | None = None,
    lastfm_api_key: str | None = None,
    apitube_api_key: str | None = None,
    marketaux_api_key: str | None = None,
    youtube_api_key: str | None = None,
    reddit_client_id: str | None = None,
    reddit_client_secret: str | None = None,
) -> dict:
    """
    Runs every source concurrently and returns {source_name: output_csv_path
    or None on failure}. Each source is fully independent — no shared
    state, no joining — so unlike the old per-track enrichment design,
    there's no thread-safety concern here at all; this is just running
    N unrelated jobs at once so total wall-clock is close to the
    slowest single source instead of their sum.
    """
    jobs = {
        "spotify": lambda: _run_source(
            "spotify",
            lambda: spotify_source.collect_top50(
                client_id, client_secret, genius_token, lastfm_api_key
            ),
            spotify_source.save_to_csv,
        ),
        "trends": lambda: _run_source(
            "trends",
            lambda: trends_source.fetch_top_trends(limit=50),
            trends_source.save_to_csv,
        ),
        "news": lambda: _run_source(
            "news",
            lambda: news_source.fetch_top_news(limit=50, api_key=apitube_api_key),
            news_source.save_to_csv,
        ),
        "finance_news": lambda: _run_source(
            "finance_news",
            lambda: finance_news_source.fetch_top_finance_news(
                limit=50, api_token=marketaux_api_key
            ),
            finance_news_source.save_to_csv,
        ),
        "sentiment_proxies": lambda: _run_source(
            "sentiment_proxies",
            sentiment_proxies_source.fetch_all_sentiment_proxies,
            sentiment_proxies_source.save_to_csv,
        ),
        "youtube": lambda: _run_source(
            "youtube",
            lambda: youtube_source.fetch_top_videos(limit=50, api_key=youtube_api_key),
            youtube_source.save_to_csv,
        ),
        "social": lambda: _run_source(
            "social",
            lambda: social_source.fetch_top_posts(
                limit=50,
                client_id=reddit_client_id,
                client_secret=reddit_client_secret,
            ),
            social_source.save_to_csv,
        ),
    }

    results = {}
    with ThreadPoolExecutor(max_workers=len(jobs)) as executor:
        futures = {executor.submit(job): name for name, job in jobs.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
            except Exception:
                log.exception("Source '%s' raised unexpectedly", name)
                results[name] = None

    return results


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    client_id = os.environ.get("SPOTIFY_CLIENT_ID")
    client_secret = os.environ.get("SPOTIFY_CLIENT_SECRET")
    genius_token = os.environ.get("GENIUS_ACCESS_TOKEN")  # optional
    lastfm_api_key = os.environ.get("LASTFM_API_KEY")  # optional
    apitube_api_key = os.environ.get("APITUBE_API_KEY")  # optional
    marketaux_api_key = os.environ.get("MARKETAUX_API_KEY")  # optional
    youtube_api_key = os.environ.get("YOUTUBE_API_KEY")  # optional
    reddit_client_id = os.environ.get("REDDIT_CLIENT_ID")  # optional
    reddit_client_secret = os.environ.get("REDDIT_CLIENT_SECRET")  # optional

    if not client_id or not client_secret:
        log.error(
            "Missing credentials. Set SPOTIFY_CLIENT_ID and "
            "SPOTIFY_CLIENT_SECRET — either export them in your shell, or "
            "copy .env.example to .env and fill them in."
        )
        sys.exit(1)

    results = build_dataset(
        client_id,
        client_secret,
        genius_token,
        lastfm_api_key,
        apitube_api_key,
        marketaux_api_key,
        youtube_api_key,
        reddit_client_id,
        reddit_client_secret,
    )
    for name, out_path in results.items():
        status = out_path if out_path is not None else "FAILED — see warnings above"
        log.info("%-14s -> %s", name, status)


if __name__ == "__main__":
    main()
