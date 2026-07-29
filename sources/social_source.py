"""
Social Source: Reddit Top Posts (r/all)
-----------------------------------------------

Fetches today's top Reddit posts platform-wide (r/all), VADER-scored
on title+selftext, as a standalone daily snapshot — NOT filtered to
music/artist content at all. A general "what's the internet talking
about today" public-mood signal.

READ THIS FIRST:
  - Twitter/X is deliberately NOT included here, despite being in the
    original "Social Media: Reddit/Twitter" plan. Since Feb 2023,
    X's API has no free tier with usable read access — the cheapest
    paid tier ("Basic") is $200/mo and still caps monthly post reads.
    That's not viable for a hobby daily-snapshot pipeline, so this
    module is Reddit-only. If that changes, this is the file to extend
    (or add a sibling `twitter_source.py` following the same pattern).
  - Uses r/all's `top` listing with `t=day` — Reddit's own "best of
    today, across every subreddit" ranking, not a search/keyword
    filter. Matches this pipeline's "general, not artist-scoped"
    design (see build_dataset.py's docstring).
  - Auth: Reddit's script-app OAuth2 `client_credentials` grant
    (read-only, no user login/password needed) — just a client
    id/secret from a "script" app registered at
    https://www.reddit.com/prefs/apps.
  - Reddit requires a descriptive, unique User-Agent on every request
    or it will silently rate-limit/block you regardless of auth — set
    below, override via REDDIT_USER_AGENT if you want your own.
  - Response shape: top-level data.children list; each post has
    data.{title, selftext, subreddit, score, upvote_ratio,
    num_comments, created_utc, url, permalink}. `selftext` is empty
    for link/image posts (most of r/all/top) — VADER still scores
    just the title in that case, so sentiment is rarely None here
    even though it can be for a genuinely blank title (never happens
    on Reddit, titles are required).
  - No per-item join key back to specific Spotify tracks — deliberate,
    see build_dataset.py's docstring: each source is an independent
    daily snapshot, not a per-track enrichment column.

Setup:
    pip install requests   (already a dependency)
    Register a free "script" app at https://www.reddit.com/prefs/apps,
    then add to your .env:
        REDDIT_CLIENT_ID=your_client_id
        REDDIT_CLIENT_SECRET=your_client_secret

    Run standalone: python -m sources.social_source   (from the repo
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

from .sentiment import score_text

log = logging.getLogger(__name__)

REDDIT_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
REDDIT_TOP_URL = "https://oauth.reddit.com/r/all/top"
DEFAULT_USER_AGENT = "consumer-regime-detection/0.1 (daily public-mood pipeline)"


def _get_access_token(
    client_id: str, client_secret: str, user_agent: str
) -> str | None:
    try:
        resp = requests.post(
            REDDIT_TOKEN_URL,
            data={"grant_type": "client_credentials"},
            auth=(client_id, client_secret),
            headers={"User-Agent": user_agent},
            timeout=15,
        )
        if resp.status_code in (401, 403):
            log.warning(
                "Reddit auth rejected (status %d) — check REDDIT_CLIENT_ID/"
                "REDDIT_CLIENT_SECRET.",
                resp.status_code,
            )
            return None
        resp.raise_for_status()
        return resp.json().get("access_token")
    except requests.RequestException as exc:
        log.warning("Reddit access-token request failed: %s", exc)
        return None


def fetch_top_posts(
    limit: int = 50,
    client_id: str | None = None,
    client_secret: str | None = None,
    user_agent: str | None = None,
) -> list[dict]:
    """
    Fetches Reddit's r/all "top, today" listing and returns up to
    `limit` items, ranked in Reddit's own order, each VADER-scored on
    title+selftext.

    Returns an empty list (logged, not raised) if credentials are
    missing or the request fails — this is a whole-snapshot fetch, not
    a per-row lookup, so there's no per-row fallback the old
    per-artist design had.
    """
    client_id = client_id or os.environ.get("REDDIT_CLIENT_ID")
    client_secret = client_secret or os.environ.get("REDDIT_CLIENT_SECRET")
    user_agent = user_agent or os.environ.get("REDDIT_USER_AGENT") or DEFAULT_USER_AGENT

    if not client_id or not client_secret:
        log.info(
            "REDDIT_CLIENT_ID/REDDIT_CLIENT_SECRET not set — skipping "
            "Reddit fetch."
        )
        return []

    token = _get_access_token(client_id, client_secret, user_agent)
    if not token:
        return []

    try:
        resp = requests.get(
            REDDIT_TOP_URL,
            params={"t": "day", "limit": min(limit, 100)},
            headers={
                "Authorization": f"Bearer {token}",
                "User-Agent": user_agent,
            },
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        log.warning("Reddit r/all/top fetch failed: %s", exc)
        return []

    children = (payload.get("data") or {}).get("children") or []
    if not children:
        log.warning("Reddit r/all/top returned 0 posts.")
        return []

    if len(children) < limit:
        log.info(
            "Reddit returned %d posts (requested up to %d).",
            len(children),
            limit,
        )

    results = []
    for rank, child in enumerate(children[:limit], start=1):
        post = child.get("data") or {}
        title = post.get("title") or ""
        selftext = post.get("selftext") or ""

        vader = score_text(f"{title}. {selftext}".strip())

        results.append(
            {
                "rank": rank,
                "post_id": post.get("id"),
                "title": title,
                "selftext": selftext,
                "subreddit": post.get("subreddit"),
                "score": post.get("score"),
                "upvote_ratio": post.get("upvote_ratio"),
                "num_comments": post.get("num_comments"),
                "created_utc": post.get("created_utc"),
                "url": post.get("url"),
                "permalink": (
                    f"https://reddit.com{post['permalink']}"
                    if post.get("permalink")
                    else None
                ),
                **vader,
            }
        )

    return results


def save_to_csv(posts: list[dict], output_dir: str = "data") -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    out_path = Path(output_dir) / f"social_top_{today}.csv"

    fieldnames = [
        "rank",
        "post_id",
        "title",
        "selftext",
        "subreddit",
        "score",
        "upvote_ratio",
        "num_comments",
        "created_utc",
        "url",
        "permalink",
        "sentiment_compound",
        "sentiment_pos",
        "sentiment_neu",
        "sentiment_neg",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(posts)

    return out_path


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    posts = fetch_top_posts(limit=50)
    out_path = save_to_csv(posts)
    log.info("Saved %d rows to %s", len(posts), out_path)


if __name__ == "__main__":
    main()
