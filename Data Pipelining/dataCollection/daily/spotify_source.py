"""
Daily Top 50 (USA + World) Collector
--------------------------------------

Pulls today's snapshot of the top 50 US tracks AND the top 50 World
(Global) tracks, tagged by region, and enriches each with audio
features: danceability, energy, loudness, tempo, and valence.

IMPORTANT — read before running:
1. Spotify's Web API no longer lets third-party apps retrieve the track
   list of Spotify-owned/editorial playlists (e.g. "Top 50 - USA" /
   "Top 50 - Global") at all — this has been the case since Nov 27,
   2024, and was reinforced by a Feb 2026 endpoint migration. There is
   no official API workaround. This script instead sources both daily
   charts from kworb.net, an independent, unofficial site that mirrors
   Spotify's streaming data per country. See chart_source.py's
   docstring for details and caveats — treat it as the closest
   available public proxy, not an exact reproduction of Spotify's own
   editorial playlists.
2. As of Nov 27, 2024, Spotify also deprecated the /v1/audio-features
   endpoint for all NEW apps. If your app was created/approved after
   that date, the audio-features call below will return 403 and the
   script logs a warning and continues without those columns — tempo
   in particular has no fallback (see point 5) and will simply be
   blank in that case.
3. This script captures a snapshot of *today's* charts. To build a real
   daily time series, schedule it to run once a day (e.g. via cron) —
   each run writes a new dated file rather than overwriting.
4. Requires a free Spotify Developer app (Client ID + Client Secret)
   from https://developer.spotify.com/dashboard — used here only for
   the (likely-403) audio-features attempt and for optional track
   metadata enrichment (album/release date/popularity/duration), not
   for the charts themselves anymore.
5. OPTIONAL — NLP-based feature estimation (see feature_estimation.py):
   if real audio features are unavailable (the common case now), this
   script can estimate danceability/energy/loudness/valence from
   lyrics, genre tags, and title/album text instead. Tempo has no text
   proxy and is NOT estimated — it stays blank unless the real API
   call succeeds. Requires two more free API keys:
     - GENIUS_ACCESS_TOKEN  (https://genius.com/api-clients) for lyrics
     - LASTFM_API_KEY       (https://www.last.fm/api/account/create) for
       genre tags
   These are estimates, not measurements — see feature_estimation.py's
   docstring for reliability notes per feature before using them
   analytically.
6. Each of energy/danceability/loudness/valence can have up to 2-3
   candidate values (real API, NLP lexicon estimate, genre-based
   prior) depending on what was available for that track. Rather than
   expose all of them as separate, mostly-redundant, sparse columns,
   this script consolidates each into one `<feature>_final` column —
   a plain average of whichever candidates are non-None for that
   track (see `_coalesce_mean()`). The raw real/_est/_prior values are
   still computed internally but not written to the CSV.

Setup:
    pip install requests beautifulsoup4 lyricsgenius NRCLex textblob python-dotenv
    python -m textblob.download_corpora   # one-time, needed by NRCLex

    Copy .env.example to .env and fill in your keys:
        cp .env.example .env

    python -m dataCollection.daily.spotify_source   (run from "Data Pipelining/" — this
    module uses package-relative imports, so `python spotify_source.py`
    from inside dataCollection/ will fail with an ImportError)

Output:
    data/top50_YYYY-MM-DD.csv   (one file per day, US + World rows, safe to accumulate)
"""

import csv
import datetime as dt
import logging
import os
import sys
import time
from pathlib import Path

import requests

try:
    from dotenv import load_dotenv

    load_dotenv()  # reads .env in the current directory into os.environ, if present
except ImportError:
    # python-dotenv is optional: if it's missing, real environment variables
    # (export'd in your shell, or set by your OS/CI) still work fine — you
    # just won't get automatic .env file loading.
    pass

import base64

from ..helpers.chart_source import (
    KWORB_GLOBAL_DAILY_URL,
    KWORB_US_DAILY_URL,
    enrich_with_spotify_metadata,
    fetch_daily_top_n,
)
from ..helpers.feature_estimation import EstimationCache, estimate_features
from ..helpers.track_cache import CacheLookup
from ..paths import DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

TOKEN_URL = "https://accounts.spotify.com/api/token"
API_BASE = "https://api.spotify.com/v1"
MAX_RETRY_AFTER_SECONDS = 5

AUDIO_FEATURE_COLUMNS = [
    "danceability",
    "energy",
    "loudness",
    "tempo",
    "valence",
]


def get_access_token(client_id: str, client_secret: str) -> str:
    """Client Credentials flow: enough for the public track-metadata lookup."""
    auth_header = base64.b64encode(
        f"{client_id}:{client_secret}".encode("utf-8")
    ).decode("utf-8")

    response = requests.post(
        TOKEN_URL,
        headers={
            "Authorization": f"Basic {auth_header}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        data={"grant_type": "client_credentials"},
        timeout=15,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def get_audio_features(token: str, track_ids: list[str]) -> dict[str, dict]:
    """
    Fetch audio features in batches of 100 (Spotify's max per request).

    NOTE: This endpoint is deprecated for apps created/approved after
    Nov 27, 2024. If your app doesn't have legacy extended access, every
    call here will 403 and this function returns an empty dict so the
    rest of the script still completes successfully.
    """
    features_by_id: dict[str, dict] = {}
    headers = {"Authorization": f"Bearer {token}"}

    for i in range(0, len(track_ids), 100):
        batch = track_ids[i : i + 100]
        resp = requests.get(
            f"{API_BASE}/audio-features",
            headers=headers,
            params={"ids": ",".join(batch)},
            timeout=15,
        )

        if resp.status_code == 403:
            log.warning(
                "Audio Features endpoint returned 403 (deprecated for new apps "
                "since Nov 27, 2024). Skipping audio features for this run — "
                "see script docstring for details/alternatives."
            )
            return {}

        if resp.status_code == 429:
            # Capped: confirmed live in spotify_backfill.py that blindly
            # honoring a server-sent Retry-After can mean sleeping for
            # HOURS (Spotify sent 55441s on its /v1/search rate limit) —
            # never trust that header's scale without an upper bound.
            retry_after = min(int(resp.headers.get("Retry-After", 1)), MAX_RETRY_AFTER_SECONDS)
            log.warning("Rate limited on audio-features, waiting %ss", retry_after)
            time.sleep(retry_after)
            # Retry this batch once
            resp = requests.get(
                f"{API_BASE}/audio-features",
                headers=headers,
                params={"ids": ",".join(batch)},
                timeout=15,
            )

        resp.raise_for_status()

        for feat in resp.json().get("audio_features", []):
            if not feat:
                continue
            features_by_id[feat["id"]] = {
                col: feat.get(col) for col in AUDIO_FEATURE_COLUMNS
            }

    return features_by_id


def _coalesce_mean(*values: float | None) -> float | None:
    """Averages whichever of `values` are not None; None if all are."""
    present = [v for v in values if v is not None]
    return round(sum(present) / len(present), 4) if present else None


def collect_top50(
    client_id: str,
    client_secret: str,
    genius_token: str | None = None,
    lastfm_api_key: str | None = None,
) -> list[dict]:
    log.info("Requesting access token...")
    token = get_access_token(client_id, client_secret)

    log.info("Fetching daily US Top 50 from kworb.net...")
    us_tracks = fetch_daily_top_n(n=50, url=KWORB_US_DAILY_URL, region="US")
    log.info("Retrieved %d US tracks", len(us_tracks))

    log.info("Fetching daily World (Global) Top 50 from kworb.net...")
    world_tracks = fetch_daily_top_n(n=50, url=KWORB_GLOBAL_DAILY_URL, region="World")
    log.info("Retrieved %d World tracks", len(world_tracks))

    tracks = us_tracks + world_tracks

    log.info("Enriching with Spotify track metadata (album/date/popularity)...")
    enrich_with_spotify_metadata(token, tracks)

    track_ids = list({t["track_id"] for t in tracks if t.get("track_id")})
    log.info("Attempting to fetch real audio features (may be unavailable)...")
    features = get_audio_features(token, track_ids)
    used_real_features = bool(features)

    if not used_real_features and (genius_token or lastfm_api_key):
        log.info("Real audio features unavailable — running NLP estimation instead.")
    elif not used_real_features:
        log.info(
            "Real audio features unavailable and no GENIUS_ACCESS_TOKEN/"
            "LASTFM_API_KEY set — skipping estimation. Set those env vars "
            "to enable text-based estimates."
        )

    cache = EstimationCache()

    # PERSISTENT CACHE FIRST, NETWORK SECOND. A song charting for months is
    # the same song every day, and Genius 403s every request from CI IP
    # ranges (Cloudflare bot-protection — see helpers/feature_estimation.py).
    # Reusing a locally-estimated row is both free and strictly better than
    # the genre-prior fallback the failed lookup would leave behind.
    lookup = CacheLookup()
    cache_hits = 0
    left_blank = 0

    for track in tracks:
        track["snapshot_date"] = dt.date.today().isoformat()

        feat = features.get(track.get("track_id"), {})
        for col in AUDIO_FEATURE_COLUMNS:
            track[col] = feat.get(col)
        track["audio_features_source"] = "spotify_api" if feat else None

        from_cache = None
        if not used_real_features:
            from_cache = lookup.get(
                track.get("track_id"), track.get("track_name"), track.get("artists")
            )
            if from_cache:
                track.update(from_cache)
                cache_hits += 1

        # NEVER WRITE A GENRE PRIOR FROM CI. Where lyrics are unreachable a
        # prior is the best this run could produce, but it is a VALUE, and
        # features/spotify_merge.py only replaces a value when the cache has
        # something strictly better. Committing one here would freeze the
        # coarse estimate into history. Leaving the cells blank instead lets
        # the merge fill them the moment the track is estimated locally.
        if not used_real_features and not from_cache and not lookup.lyrics_reachable():
            left_blank += 1
            continue

        if not used_real_features and not from_cache and (genius_token or lastfm_api_key):
            primary_artist = (track.get("artists") or "").split(",")[0].strip()
            log.info(
                "Estimating features for '%s' by %s (rank %s)",
                track["track_name"],
                primary_artist,
                track["rank"],
            )
            estimated = estimate_features(
                track_name=track["track_name"],
                artist=primary_artist,
                album_name=track.get("album_name"),
                genius_token=genius_token,
                lastfm_api_key=lastfm_api_key,
                cache=cache,
            )
            track.update(estimated)
            if not track["audio_features_source"]:
                track["audio_features_source"] = "nlp_estimate"

        # Consolidate each feature's redundant real/estimate/prior columns
        # into one "final" value (plain average of whichever are present) —
        # a model shouldn't have to learn to combine 2-3 sparse, overlapping
        # columns for the same underlying concept itself.
        #
        # SKIPPED ON A CACHE HIT: the cache stores the already-consolidated
        # *_final values, and their inputs are absent on this run, so
        # recomputing would overwrite good cached numbers with None.
        if from_cache:
            continue

        track["energy_final"] = _coalesce_mean(
            track.get("energy"), track.get("energy_est"), track.get("energy_prior")
        )
        track["danceability_final"] = _coalesce_mean(
            track.get("danceability"), track.get("danceability_prior")
        )
        track["loudness_final"] = _coalesce_mean(
            track.get("loudness"), track.get("loudness_prior")
        )
        track["valence_final"] = _coalesce_mean(
            track.get("valence"), track.get("valence_est"), track.get("valence_prior")
        )

    if len(lookup):
        log.info(
            "Track feature cache: %d/%d served from cache, %d estimated, %d left "
            "blank for a later local pass",
            cache_hits, len(tracks), len(tracks) - cache_hits - left_blank, left_blank,
        )
    return tracks


def save_to_csv(tracks: list[dict], output_dir: str | Path = DATA_DIR) -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    out_path = Path(output_dir) / f"top50_{today}.csv"

    fieldnames = [
        "snapshot_date",
        "region",
        "rank",
        "track_id",
        "track_name",
        "artists",
        "days_on_chart",
        "peak_rank",
        "streams",
        "album_name",
        "release_date",
        "popularity",
        "duration_ms",
        "explicit",
        "audio_features_source",
        # tempo has no NLP estimate — it stays blank unless the real
        # Spotify audio-features call succeeded (see AUDIO_FEATURE_COLUMNS).
        "tempo",
        # Consolidated features: plain average of whichever of
        # {real, NLP lexicon estimate, genre-based prior} were available
        # for that track — see _coalesce_mean() in collect_top50(). The
        # individual real/_est/_prior columns are intentionally NOT
        # exposed here anymore; they were redundant, overlapping signals
        # for the same concept.
        "energy_final",
        "danceability_final",
        "loudness_final",
        "valence_final",
        "lyrics_found",
        "genre_tags",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(tracks)

    return out_path


def main():
    client_id = os.environ.get("SPOTIFY_CLIENT_ID")
    client_secret = os.environ.get("SPOTIFY_CLIENT_SECRET")
    genius_token = os.environ.get("GENIUS_ACCESS_TOKEN")  # optional
    lastfm_api_key = os.environ.get("LASTFM_API_KEY")  # optional

    if not client_id or not client_secret:
        log.error(
            "Missing credentials. Set SPOTIFY_CLIENT_ID and "
            "SPOTIFY_CLIENT_SECRET — either export them in your shell, or "
            "copy .env.example to .env and fill them in."
        )
        sys.exit(1)

    if not genius_token and not lastfm_api_key:
        log.info(
            "GENIUS_ACCESS_TOKEN / LASTFM_API_KEY not set — NLP feature "
            "estimation will be skipped if real audio features are "
            "unavailable. Add them to your .env file to enable it."
        )

    tracks = collect_top50(client_id, client_secret, genius_token, lastfm_api_key)
    out_path = save_to_csv(tracks)
    log.info("Saved %d rows to %s", len(tracks), out_path)


if __name__ == "__main__":
    main()