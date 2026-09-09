"""
YouTube Source: YouTube Data API v3 Most-Popular Chart
------------------------------------------------------------

Fetches today's top trending YouTube videos (the platform's own
"most popular" chart), VADER-scored on title+description, as a
standalone daily snapshot — NOT filtered to music/artist content at
all. A general "what's popular in video today" public-mood signal.

READ THIS FIRST:
  - Uses the `videos` endpoint with `chart=mostPopular` — this is
    YouTube's own per-region trending chart (the same one shown on
    youtube.com/feed/trending), not a search. No query term at all,
    matching the rest of this pipeline's "general, not artist-scoped"
    design (see build_dataset.py's docstring).
  - `regionCode=US` scopes the chart to a country, matching the
    Spotify/trends/news sources, which are all US-scoped.
  - `maxResults=50` is the API's hard per-page cap, so requesting up
    to 50 items is always a single request — no pagination needed.
  - Response shape (per Google's docs): top-level "items" list; each
    video has snippet.{title, description, channelTitle, publishedAt,
    categoryId, tags} and statistics.{viewCount, likeCount,
    commentCount} (statistics fields are strings, not ints, per the
    API — cast on read).
  - Free quota is 10,000 units/day; a `videos.list` call costs 1 unit
    regardless of `part` count, so one run of this module costs 1 unit
    — effectively unlimited for a once/day pipeline.
  - `likeCount`/`commentCount` can be entirely absent from a video's
    statistics if the uploader disabled that count — left blank
    (None) rather than assumed 0, since 0 and "hidden" are not the
    same thing.
  - No per-item join key back to specific Spotify tracks — deliberate,
    see build_dataset.py's docstring: each source is an independent
    daily snapshot, not a per-track enrichment column.

Setup:
    pip install requests   (already a dependency)
    Get a free API key at https://console.cloud.google.com/apis/credentials
    (enable "YouTube Data API v3" on the project first), then add to
    your .env:
        YOUTUBE_API_KEY=your_key_here

    Run standalone: python -m dataCollection.daily.youtube_source   (from the repo
    root — this module uses package-relative imports)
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

YOUTUBE_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"


def fetch_top_videos(
    limit: int = 50, region_code: str = "US", api_key: str | None = None
) -> list[dict]:
    """
    Fetches YouTube's "most popular" chart for `region_code` and
    returns up to `limit` items, ranked in YouTube's own trending
    order, each VADER-scored on title+description.

    Returns an empty list (logged, not raised) if no API key is set or
    the request fails — this is a whole-snapshot fetch, not a per-row
    lookup, so there's no per-row fallback the old per-artist design
    had.
    """
    api_key = api_key or os.environ.get("YOUTUBE_API_KEY")
    if not api_key:
        log.info("YOUTUBE_API_KEY not set — skipping YouTube fetch.")
        return []

    params = {
        "part": "snippet,statistics",
        "chart": "mostPopular",
        "regionCode": region_code,
        "maxResults": min(limit, 50),
        "key": api_key,
    }

    try:
        resp = requests.get(YOUTUBE_VIDEOS_URL, params=params, timeout=20)

        if resp.status_code in (400, 401, 403):
            log.warning(
                "YouTube API rejected the request (status %d) — check "
                "YOUTUBE_API_KEY and that 'YouTube Data API v3' is enabled "
                "on the project. Body: %s",
                resp.status_code,
                resp.text[:300],
            )
            return []

        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        log.warning("YouTube videos.list fetch failed: %s", exc)
        return []

    videos = payload.get("items") or []
    if not videos:
        log.warning("YouTube mostPopular chart returned 0 videos.")
        return []

    if len(videos) < limit:
        log.info(
            "YouTube returned %d videos (requested up to %d).",
            len(videos),
            limit,
        )

    results = []
    for rank, video in enumerate(videos[:limit], start=1):
        snippet = video.get("snippet") or {}
        statistics = video.get("statistics") or {}
        title = snippet.get("title") or ""
        description = snippet.get("description") or ""

        vader = score_text(f"{title}. {description}".strip())

        results.append(
            {
                "rank": rank,
                "video_id": video.get("id"),
                "title": title,
                "description": description,
                "channel_title": snippet.get("channelTitle"),
                "published_at": snippet.get("publishedAt"),
                "category_id": snippet.get("categoryId"),
                "view_count": statistics.get("viewCount"),
                "like_count": statistics.get("likeCount"),
                "comment_count": statistics.get("commentCount"),
                **vader,
            }
        )

    return results


def save_to_csv(videos: list[dict], output_dir: str | Path = DATA_DIR) -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    out_path = Path(output_dir) / f"youtube_top_{today}.csv"

    fieldnames = [
        "rank",
        "video_id",
        "title",
        "description",
        "channel_title",
        "published_at",
        "category_id",
        "view_count",
        "like_count",
        "comment_count",
        "sentiment_compound",
        "sentiment_pos",
        "sentiment_neu",
        "sentiment_neg",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(videos)

    return out_path


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    videos = fetch_top_videos(limit=50)
    out_path = save_to_csv(videos)
    log.info("Saved %d rows to %s", len(videos), out_path)


if __name__ == "__main__":
    main()
