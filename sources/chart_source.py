"""
Chart Source: kworb.net Daily US Spotify Chart
------------------------------------------------

WHY THIS EXISTS:
Spotify's Web API no longer lets third-party apps retrieve the track
list of Spotify-owned/editorial playlists (like "Top 50 - USA"):
  - Since Nov 27, 2024, Spotify-curated playlists have been off-limits
    to third-party apps entirely.
  - A February 2026 API migration additionally renamed
    /playlists/{id}/tracks to /playlists/{id}/items and restricted it
    to return contents only for playlists the requesting app/user
    actually owns. Spotify's own playlists return metadata only, no
    track list, via either endpoint name.
There is currently no official API path to pull that specific chart.

kworb.net (https://kworb.net/spotify/) is an independent, unofficial
site that mirrors Spotify's daily/weekly streaming charts per country
(plus an aggregated "Global" chart), updated daily, and has been used
this way in numerous public research projects. It is NOT affiliated
with Spotify, and its numbers are computed by kworb from Spotify's
public streaming data, not the exact same ranking algorithm Spotify
used to expose via the old playlist endpoint. Treat it as the closest
available public proxy for "today's top tracks," not a literal
reproduction of Spotify's own editorial playlists ("Top 50 - USA" /
"Top 50 - Global").

Be a polite scraper: this module fetches the page once per run. Don't
poll it more than once a day, and check kworb.net's site for any usage
notes before scaling this up.
"""

from __future__ import annotations

import logging
import re

import requests
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)

KWORB_US_DAILY_URL = "https://kworb.net/spotify/country/us_daily.html"
KWORB_GLOBAL_DAILY_URL = "https://kworb.net/spotify/country/global_daily.html"

# kworb links to each track's own page — this could render as an absolute
# path (/spotify/track/{id}.html), a fully-qualified URL, or a relative
# path (../track/{id}.html) depending on which page you're on. Match on
# "track/{id}.html" without anchoring to a specific prefix so it's robust
# to whichever form the live page actually uses.
TRACK_LINK_PATTERN = re.compile(r"track/([A-Za-z0-9]+)\.html", re.IGNORECASE)
ARTIST_LINK_PATTERN = re.compile(r"artist/([A-Za-z0-9]+)\.html", re.IGNORECASE)

REQUEST_HEADERS = {
    # A descriptive, honest User-Agent is good practice for scraping.
    "User-Agent": "consumer-confidence-research-bot/1.0 (personal research project)"
}


def fetch_daily_top_n(
    n: int = 50, url: str = KWORB_US_DAILY_URL, region: str = "US"
) -> list[dict]:
    """
    Scrapes a kworb daily chart page (US or Global by default) and returns
    the top `n` rows.

    Returns a list of dicts with: rank, track_name, artists, track_id,
    days_on_chart, peak_rank, streams, chart_source, region.

    Raises requests.HTTPError if the page itself can't be fetched.
    Rows that fail to parse are skipped with a warning rather than
    crashing the whole run — chart page markup can change without notice
    since this isn't a stable, versioned API.
    """
    resp = requests.get(url, headers=REQUEST_HEADERS, timeout=20)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    table = soup.find("table")
    if table is None:
        raise ValueError(
            "No <table> found on kworb page — the page layout may have "
            "changed. Check the URL manually: " + url
        )

    rows = table.find_all("tr")
    results = []

    for row in rows:
        if len(results) >= n:
            break

        cells = row.find_all("td")
        if not cells:
            continue  # header row

        try:
            rank = int(cells[0].get_text(strip=True))
        except ValueError:
            continue  # not a data row

        # The "Artist and Title" cell contains one or more artist links
        # and exactly one track link; the track link's anchor text is
        # the track title.
        title_cell = None
        for cell in cells:
            if cell.find("a", href=TRACK_LINK_PATTERN):
                title_cell = cell
                break
        if title_cell is None:
            if rank <= 2:
                # Only dump full HTML for the first couple of failures —
                # enough to diagnose a real layout change without spamming
                # the log for all 200 rows.
                log.warning(
                    "Row %d: couldn't find track link, skipping. Row HTML "
                    "for debugging:\n%s",
                    rank,
                    row,
                )
            else:
                log.warning("Row %d: couldn't find track link, skipping", rank)
            continue

        track_link = title_cell.find("a", href=TRACK_LINK_PATTERN)
        track_id_match = TRACK_LINK_PATTERN.search(track_link["href"])
        track_id = track_id_match.group(1) if track_id_match else None
        track_name = track_link.get_text(strip=True)

        artist_links = title_cell.find_all("a", href=ARTIST_LINK_PATTERN)
        artists = ", ".join(a.get_text(strip=True) for a in artist_links) or None

        # Remaining numeric columns, in kworb's standard column order:
        # Pos, P+, Artist and Title, Days, Pk, (x?), Streams, Streams+, 7Day, 7Day+, Total
        def cell_text(index: int) -> str | None:
            return cells[index].get_text(strip=True) if index < len(cells) else None

        results.append(
            {
                "rank": rank,
                "track_name": track_name,
                "artists": artists,
                "track_id": track_id,
                "days_on_chart": cell_text(3),
                "peak_rank": cell_text(4),
                "streams": cell_text(6),
                "chart_source": "kworb_scrape",
                "region": region,
            }
        )

    if not results:
        raise ValueError(
            "Parsed 0 rows from kworb page — layout likely changed. "
            "Inspect the page manually before re-running: " + url
        )

    if len(results) < n:
        log.warning(
            "Requested top %d but only parsed %d rows — some rows may "
            "have failed to parse (see warnings above).",
            n,
            len(results),
        )

    return results


def enrich_with_spotify_metadata(token: str, tracks: list[dict]) -> None:
    """
    Fills in album_name/release_date/popularity/duration_ms/explicit for
    each track IN PLACE, using Spotify's basic GET /v1/tracks endpoint
    (batch lookup by ID, up to 50 per call — this is NOT one of the
    deprecated endpoints, just the standard track-metadata lookup).

    If this call fails for any reason (including future deprecation),
    logs a warning and leaves those fields as None rather than crashing.
    """
    ids = [t["track_id"] for t in tracks if t.get("track_id")]
    if not ids:
        return

    headers = {"Authorization": f"Bearer {token}"}
    metadata_by_id: dict[str, dict] = {}

    try:
        for i in range(0, len(ids), 50):
            batch = ids[i : i + 50]
            resp = requests.get(
                "https://api.spotify.com/v1/tracks",
                headers=headers,
                params={"ids": ",".join(batch), "market": "US"},
                timeout=15,
            )
            resp.raise_for_status()
            for t in resp.json().get("tracks", []):
                if not t:
                    continue
                metadata_by_id[t["id"]] = {
                    "album_name": (t.get("album") or {}).get("name"),
                    "release_date": (t.get("album") or {}).get("release_date"),
                    "popularity": t.get("popularity"),
                    "duration_ms": t.get("duration_ms"),
                    "explicit": t.get("explicit"),
                }
    except requests.RequestException as exc:
        log.warning(
            "Spotify track-metadata enrichment failed (%s) — continuing "
            "with chart data only, metadata fields will be blank.",
            exc,
        )
        return

    for t in tracks:
        meta = metadata_by_id.get(t.get("track_id"), {})
        t["album_name"] = meta.get("album_name")
        t["release_date"] = meta.get("release_date")
        t["popularity"] = meta.get("popularity")
        t["duration_ms"] = meta.get("duration_ms")
        t["explicit"] = meta.get("explicit")