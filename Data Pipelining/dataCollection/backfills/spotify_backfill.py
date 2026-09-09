"""
Spotify Backfill: Ingest External Historical Top-50 Dataset
------------------------------------------------------------

One-time (or occasional) ingestion script that takes a historical
daily Spotify Top-50 CSV — collected by a third party
(github.com/anxods/spotify-top-50-songs) via Spotify's playlist API
before it was deprecated for third-party apps on Nov 27, 2024 — and
reshapes it into the SAME schema spotify_source.py produces, including
running the same NLP-based audio-feature estimation
(feature_estimation.py) this project already uses for live daily
rows, so historical and live rows are directly comparable/
concatenable.

READ THIS FIRST:
  - INPUT: expects a CSV with columns date,position,song,artist,
    popularity,duration_ms,album_type,total_tracks,release_date,
    is_explicit,album_cover_url — the exact shape of
    github.com/anxods/spotify-top-50-songs's per-country files. That
    repo covers 2023-05-18 to 2024-11-27 (556 days) across 9
    countries; only the US file has been used/tested here. No license
    is specified on that repo — treat this as personal-research use,
    not something to redistribute.
  - NLP ESTIMATION RUNS ONCE PER UNIQUE (track, artist) PAIR, not once
    per row — a Top-50 chart has huge day-to-day overlap (977 unique
    tracks across 27,800 rows in the US file tested), so this avoids
    ~28x redundant Genius/Last.fm lookups. Same EstimationCache used
    by spotify_source.py, just applied across the whole file up front
    instead of within a single day's batch.
  - RESILIENCE: this can run for 15-20+ minutes across hundreds of
    unique tracks. Two things confirmed live and handled:
    (1) a single Genius/Last.fm/Spotify call can hang indefinitely —
    an established TCP connection that never receives a response,
    which the underlying library's own `timeout=` didn't catch. Each
    track's estimation runs in a worker thread with a hard
    PER_TRACK_TIMEOUT_SECONDS deadline; a track that times out is
    left blank rather than freezing the whole run.
    (2) progress is checkpointed to a hidden CSV
    (data/.spotify_backfill_checkpoint.csv) every
    CHECKPOINT_FLUSH_EVERY tracks and reloaded on startup, so a crash,
    hang, or Ctrl-C doesn't throw away already-completed work — just
    re-run the same command and it resumes.
    (3) Spotify's Client Credentials token expires after 3600s — a run
    over hundreds of tracks can take longer than that, so the token is
    proactively refreshed every TOKEN_REFRESH_INTERVAL_SECONDS rather
    than fetched once at the start and reused for the whole run.
    (4) Spotify search gets its OWN timeout budget, separate from the
    NLP (lyrics/genre) estimation — they used to share one, and since
    lyrics/genre are slower and flakier, they regularly consumed the
    whole budget before search (always last) got a turn. Confirmed
    live: a full run came back with lyrics_found true 62% of the time
    but track_id populated 0% of the time.
    (5) search_track()'s 429 handling caps how long it will ever sleep
    for (MAX_RETRY_AFTER_SECONDS) rather than blindly honoring
    whatever Retry-After value the server sends — confirmed live,
    Spotify sent 55441 (>15 hours) once this script's own search
    volume crossed its rate limit; sleeping that out inside a single
    call would have deadlocked it far past any outer timeout's ability
    to save it. A rate limit that severe means the run needs to stop
    trying for a long time, not retry-within-the-call.
    (6) Token-freshness tracking uses time.time() (wall clock), NOT
    time.monotonic() — confirmed live, TWICE, that a 45-minute
    monotonic-based refresh check failed to fire even after 60+ real
    minutes had passed (a token fetched at 11:47 wasn't refreshed
    before it hit its real 60-minute expiry at 12:47). monotonic()'s
    behavior across whatever suspension/scheduling happened on this
    machine did not reliably track real elapsed time; wall-clock time
    unambiguously does, which is what actually matters here since the
    token's expiry is a real-world server-side deadline, not a
    CPU-time budget.
  - GENIUS LYRICS LOOKUPS ONLY WORK FROM A CLEAN (non-cloud) IP — see
    feature_estimation.py's docstring: Genius blocks GitHub Actions'
    runner IPs via Cloudflare. Run this locally, not from CI. If
    lyrics genuinely can't be fetched, valence still gets a
    genre-based prior fallback (same as live collection), just a
    weaker estimate.
  - track_id/album_name are NOT in the source CSV at all (the site
    only exposed playlist-level fields, not full track objects). If
    Spotify credentials are available, this script looks each unique
    track up via Spotify's /v1/search endpoint (NOT one of the
    deprecated endpoints — regular catalog search still works for any
    app) to fill both in as a bonus. Best-effort: ambiguous title/
    artist matches, or tracks since removed from Spotify's catalog,
    are left blank rather than guessed.
  - `region` is NOT a column in the source file — it's implied by
    which per-country file you're ingesting. Pass it via --region.
  - Columns with NO possible source in this data stay blank, same as
    they would for any snapshot missing that signal: days_on_chart,
    peak_rank, streams (all kworb-specific chart-momentum fields) and
    tempo (no text-based estimate exists for tempo — see
    feature_estimation.py).
  - Two source columns that don't exist in our own schema (album_type,
    total_tracks) are kept as EXTRA columns rather than discarded —
    genuinely useful fields our own daily collection doesn't have.
    Sources are never joined at collection time (see
    build_dataset.py's docstring), so extra/missing columns here are
    fine.

Output: data/top50_historical_ingested.csv — one consolidated file
(NOT split by day, unlike spotify_source.py's daily snapshots), since
this is a one-time backfill of many days at once. Rewritten in full
each run.

Setup:
    Same as spotify_source.py (GENIUS_ACCESS_TOKEN/LASTFM_API_KEY
    optional but recommended, SPOTIFY_CLIENT_ID/SECRET optional for
    the track_id/album_name lookup).

    Run standalone (from "Data Pipelining/" — this module uses
    package-relative imports):
        python -m dataCollection.backfills.spotify_backfill --input spotify-streaming-top-50-usa.csv --region US
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import threading
import time
from pathlib import Path

import pandas as pd
import requests

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from ..helpers.feature_estimation import EstimationCache, estimate_features
from ..daily.spotify_source import get_access_token
from ..paths import DATA_DIR

log = logging.getLogger(__name__)

SPOTIFY_SEARCH_URL = "https://api.spotify.com/v1/search"
MAX_RETRY_AFTER_SECONDS = 5

# Observed live: a single Genius/Last.fm/Spotify call can hang far past its
# own `timeout=` param (an established TCP connection that never receives a
# response) — the requests-level timeout doesn't always save you. Wrapping
# each track's work in a hard wall-clock deadline via a worker thread means
# one stuck track can never freeze the whole run; the abandoned thread just
# leaks until its own socket eventually gives up.
PER_TRACK_TIMEOUT_SECONDS = 20

# Checkpointing: this script can run for 15-20+ minutes over hundreds of
# unique tracks, each requiring several network calls — losing all of that
# to a crash, a hang, or a Ctrl-C would be a real waste. Progress is
# flushed to CHECKPOINT_FILENAME every CHECKPOINT_FLUSH_EVERY tracks, and
# reloaded on startup so a re-run resumes instead of starting over.
CHECKPOINT_FILENAME = ".spotify_backfill_checkpoint.csv"
CHECKPOINT_FLUSH_EVERY = 10

# Spotify's Client Credentials token expires after 3600s. A run over
# hundreds of tracks (each with a couple network calls, plus whatever time
# is lost to PER_TRACK_TIMEOUT_SECONDS timeouts) can easily run past an
# hour — without a refresh, track_id/album_name lookups would silently
# start failing partway through (a 401 degrades to "no match found" in
# search_track(), not a crash, so this would go unnoticed without an
# explicit refresh). Refreshed well before the real expiry, not at it.
TOKEN_REFRESH_INTERVAL_SECONDS = 2700  # 45 minutes

ESTIMATION_OUTPUT_COLS = [
    "lyrics_found",
    "valence_est",
    "energy_est",
    "genre_tags",
    "energy_prior",
    "danceability_prior",
    "loudness_prior",
    "valence_prior",
    "track_id",
    "album_name",
    "audio_features_source",
]

OUTPUT_FIELDNAMES = [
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
    "tempo",
    "energy_final",
    "danceability_final",
    "loudness_final",
    "valence_final",
    "lyrics_found",
    "genre_tags",
    # extras present in this source but not in spotify_source.py's schema
    "album_type",
    "total_tracks",
]


def search_track(token: str, track_name: str, artist: str) -> dict:
    """
    Best-effort Spotify catalog search for a (track_name, artist) pair
    — this hits the regular, non-deprecated /v1/search endpoint, not
    audio-features. Returns {"track_id": ..., "album_name": ...} with
    either value None if no confident match was found or the request
    failed; never raises.
    """
    primary_artist = (artist or "").split(",")[0].split("&")[0].strip()
    query = f"track:{track_name} artist:{primary_artist}"

    try:
        resp = requests.get(
            SPOTIFY_SEARCH_URL,
            headers={"Authorization": f"Bearer {token}"},
            params={"q": query, "type": "track", "limit": 1},
            timeout=15,
        )
        if resp.status_code == 429:
            # NEVER blindly honor an arbitrarily large Retry-After — confirmed
            # live, Spotify sent 55441 (>15 hours) after this script's own
            # search volume crossed its rate limit, and sleeping that out
            # inside a single call effectively deadlocks it. Cap the wait;
            # if the real required wait is longer than that, just give up on
            # this track like any other failure — a hard rate limit lasting
            # hours means retrying THIS call won't help anyway.
            retry_after = min(int(resp.headers.get("Retry-After", 1)), MAX_RETRY_AFTER_SECONDS)
            time.sleep(retry_after)
            resp = requests.get(
                SPOTIFY_SEARCH_URL,
                headers={"Authorization": f"Bearer {token}"},
                params={"q": query, "type": "track", "limit": 1},
                timeout=15,
            )
        resp.raise_for_status()
        items = (resp.json().get("tracks") or {}).get("items") or []
    except requests.RequestException as exc:
        log.warning("Spotify search failed for %s - %s: %s", artist, track_name, exc)
        return {"track_id": None, "album_name": None}

    if not items:
        return {"track_id": None, "album_name": None}

    track = items[0]
    return {
        "track_id": track.get("id"),
        "album_name": (track.get("album") or {}).get("name"),
    }


def _load_checkpoint(checkpoint_path: Path) -> dict[tuple[str, str], dict]:
    """Loads previously-completed (track_name, artists) -> estimated-features
    rows from a checkpoint file, if one exists. Returns {} otherwise."""
    if not checkpoint_path.exists():
        return {}

    df = pd.read_csv(checkpoint_path)
    per_track: dict[tuple[str, str], dict] = {}
    for _, row in df.iterrows():
        key = (row["track_name"], row["artists"])
        per_track[key] = {col: row.get(col) for col in ESTIMATION_OUTPUT_COLS}

    log.info(
        "Resuming from checkpoint: %d tracks already done (%s)",
        len(per_track),
        checkpoint_path,
    )
    return per_track


def _save_checkpoint(
    checkpoint_path: Path, per_track_features: dict[tuple[str, str], dict]
) -> None:
    rows = [
        {"track_name": track_name, "artists": artists, **features}
        for (track_name, artists), features in per_track_features.items()
    ]
    pd.DataFrame(rows, columns=["track_name", "artists", *ESTIMATION_OUTPUT_COLS]).to_csv(
        checkpoint_path, index=False
    )


def _run_with_timeout(fn, args: tuple, timeout: float):
    """
    Runs fn(*args) in a DAEMON thread and returns its result, or None if
    it doesn't finish within `timeout` seconds. Deliberately NOT
    concurrent.futures.ThreadPoolExecutor: its worker threads are
    non-daemon (joined at interpreter exit since Python 3.9), so a truly
    stuck call still blocks the whole process from exiting even after
    you've "given up" on it — confirmed live, the executor's own
    shutdown(wait=True) on context-exit re-blocks on the exact hang this
    was supposed to escape. A raw daemon thread has no such join-on-exit
    behavior: an abandoned stuck thread just leaks silently in the
    background and never prevents the process from finishing.
    """
    result: queue.Queue = queue.Queue(maxsize=1)

    def worker():
        try:
            result.put(("ok", fn(*args)))
        except Exception as exc:  # noqa: BLE001 - surfaced to caller below
            result.put(("error", exc))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    if thread.is_alive():
        return None, True  # timed out

    status, payload = result.get_nowait()
    if status == "error":
        raise payload
    return payload, False


def _estimate_one_track(
    track_name: str,
    primary_artist: str,
    genius_token: str | None,
    lastfm_api_key: str | None,
    cache: EstimationCache,
) -> dict:
    """
    NLP feature estimation ONLY (lyrics + genre) — run inside a worker
    thread by `ingest()` so a hard deadline can be enforced even if an
    underlying network call never respects its own timeout (observed
    live — see PER_TRACK_TIMEOUT_SECONDS).

    Deliberately does NOT also do the Spotify search here anymore: this
    used to run lyrics + genre + Spotify search under one shared
    timeout budget, and since lyrics/genre are the slower, flakier
    calls, they regularly consumed the whole budget before Spotify
    search — always LAST in the sequence — ever got a turn. Confirmed
    live: a full backfill run came back with lyrics_found true for 62%
    of tracks but track_id populated for 0%. Spotify search now gets
    its own independent timeout window in ingest(), called separately.
    """
    estimated = estimate_features(
        track_name=track_name,
        artist=primary_artist,
        album_name=None,
        genius_token=genius_token,
        lastfm_api_key=lastfm_api_key,
        cache=cache,
    )
    estimated["audio_features_source"] = (
        "nlp_estimate" if (genius_token or lastfm_api_key) else None
    )
    return estimated


def ingest(
    input_path: str,
    region: str,
    spotify_client_id: str | None = None,
    spotify_client_secret: str | None = None,
    genius_token: str | None = None,
    lastfm_api_key: str | None = None,
    checkpoint_dir: str = "data",
) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    log.info("Loaded %d rows from %s", len(df), input_path)

    df = df.rename(
        columns={
            "date": "snapshot_date",
            "position": "rank",
            "song": "track_name",
            "artist": "artists",
            "is_explicit": "explicit",
        }
    )

    unique_tracks = df[["track_name", "artists"]].drop_duplicates().reset_index(drop=True)
    log.info(
        "%d unique (track, artist) pairs out of %d rows — NLP/search "
        "estimation runs once per pair, not once per row",
        len(unique_tracks),
        len(df),
    )

    token = None
    token_fetched_at = None
    if spotify_client_id and spotify_client_secret:
        try:
            token, timed_out = _run_with_timeout(
                get_access_token,
                (spotify_client_id, spotify_client_secret),
                timeout=PER_TRACK_TIMEOUT_SECONDS,
            )
            if timed_out:
                log.warning(
                    "Spotify auth timed out after %ss — track_id/album_name "
                    "lookup skipped, NLP feature estimation still runs.",
                    PER_TRACK_TIMEOUT_SECONDS,
                )
            else:
                token_fetched_at = time.time()
        except requests.RequestException as exc:
            log.warning(
                "Spotify auth failed (%s) — track_id/album_name lookup skipped, "
                "NLP feature estimation still runs.",
                exc,
            )
    else:
        log.info(
            "SPOTIFY_CLIENT_ID/SECRET not set — skipping track_id/album_name "
            "lookup (NLP feature estimation still runs if Genius/Last.fm keys "
            "are set)."
        )

    if not genius_token and not lastfm_api_key:
        log.info(
            "GENIUS_ACCESS_TOKEN/LASTFM_API_KEY not set — energy/danceability/"
            "loudness/valence will be left blank for every track."
        )

    checkpoint_path = Path(checkpoint_dir) / CHECKPOINT_FILENAME
    per_track_features: dict[tuple[str, str], dict] = _load_checkpoint(checkpoint_path)
    cache = EstimationCache()

    remaining = [
        (row["track_name"], row["artists"])
        for _, row in unique_tracks.iterrows()
        if (row["track_name"], row["artists"]) not in per_track_features
    ]
    log.info(
        "%d tracks already checkpointed, %d remaining to estimate",
        len(unique_tracks) - len(remaining),
        len(remaining),
    )

    for i, (track_name, artist) in enumerate(remaining):
        primary_artist = (artist or "").split(",")[0].split("&")[0].strip()

        if (
            token
            and token_fetched_at is not None
            and time.time() - token_fetched_at > TOKEN_REFRESH_INTERVAL_SECONDS
        ):
            log.info("Spotify access token is approaching expiry — refreshing.")
            try:
                new_token, timed_out = _run_with_timeout(
                    get_access_token,
                    (spotify_client_id, spotify_client_secret),
                    timeout=PER_TRACK_TIMEOUT_SECONDS,
                )
                if timed_out:
                    log.warning(
                        "Spotify token refresh timed out after %ss — will "
                        "retry next track; keeping the old (possibly expired) "
                        "token for now.",
                        PER_TRACK_TIMEOUT_SECONDS,
                    )
                else:
                    token = new_token
                    token_fetched_at = time.time()
            except requests.RequestException as exc:
                log.warning(
                    "Spotify token refresh failed (%s) — track_id/album_name "
                    "lookup will start failing until this succeeds.",
                    exc,
                )

        log.info(
            "[%d/%d] Estimating features for '%s' by %s",
            i + 1,
            len(remaining),
            track_name,
            primary_artist,
        )

        estimated, timed_out = _run_with_timeout(
            _estimate_one_track,
            (track_name, primary_artist, genius_token, lastfm_api_key, cache),
            timeout=PER_TRACK_TIMEOUT_SECONDS,
        )
        if timed_out:
            log.warning(
                "Timed out after %ss on NLP estimation for '%s' by %s — "
                "leaving lyrics/genre features blank and moving on (the "
                "stuck network call is abandoned, not cancelled — it'll "
                "linger silently in the background as a daemon thread, "
                "never blocking this script from finishing).",
                PER_TRACK_TIMEOUT_SECONDS,
                track_name,
                primary_artist,
            )
            estimated = {
                col: None for col in ESTIMATION_OUTPUT_COLS if col not in ("track_id", "album_name")
            }

        # Spotify search runs with its OWN timeout budget, separate from the
        # NLP estimation above — it used to share one budget with the
        # (slower, flakier) lyrics/genre calls and, being last in sequence,
        # was effectively starved: confirmed live, a full run came back with
        # lyrics_found true 62% of the time but track_id populated 0% of the
        # time. See _estimate_one_track()'s docstring.
        if token:
            search_result, search_timed_out = _run_with_timeout(
                search_track,
                (token, track_name, primary_artist),
                timeout=PER_TRACK_TIMEOUT_SECONDS,
            )
            if search_timed_out:
                log.warning(
                    "Timed out after %ss on Spotify search for '%s' by %s — "
                    "leaving track_id/album_name blank.",
                    PER_TRACK_TIMEOUT_SECONDS,
                    track_name,
                    primary_artist,
                )
                estimated.update({"track_id": None, "album_name": None})
            else:
                estimated.update(search_result)
            time.sleep(0.1)
        else:
            estimated.setdefault("track_id", None)
            estimated.setdefault("album_name", None)

        per_track_features[(track_name, artist)] = estimated

        if (i + 1) % CHECKPOINT_FLUSH_EVERY == 0:
            _save_checkpoint(checkpoint_path, per_track_features)
            log.info("Checkpoint saved (%d tracks done)", len(per_track_features))

    _save_checkpoint(checkpoint_path, per_track_features)

    for col in ESTIMATION_OUTPUT_COLS:
        df[col] = df.apply(
            lambda r, c=col: per_track_features.get((r["track_name"], r["artists"]), {}).get(c),
            axis=1,
        )

    def coalesce_mean(*values):
        present = [v for v in values if pd.notna(v)]
        return round(sum(present) / len(present), 4) if present else None

    df["energy_final"] = df.apply(
        lambda r: coalesce_mean(r.get("energy"), r.get("energy_est"), r.get("energy_prior")),
        axis=1,
    )
    df["danceability_final"] = df.apply(
        lambda r: coalesce_mean(r.get("danceability"), r.get("danceability_prior")), axis=1
    )
    df["loudness_final"] = df.apply(
        lambda r: coalesce_mean(r.get("loudness"), r.get("loudness_prior")), axis=1
    )
    df["valence_final"] = df.apply(
        lambda r: coalesce_mean(r.get("valence"), r.get("valence_est"), r.get("valence_prior")),
        axis=1,
    )

    df["region"] = region
    for col in ["days_on_chart", "peak_rank", "streams"]:
        df[col] = None

    for col in OUTPUT_FIELDNAMES:
        if col not in df.columns:
            df[col] = None

    return df[OUTPUT_FIELDNAMES]


def save_to_csv(df: pd.DataFrame, output_dir: str | Path = DATA_DIR) -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "top50_historical_ingested.csv"
    df.to_csv(out_path, index=False)
    return out_path


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to the source CSV")
    parser.add_argument("--region", default="US", help="Region tag for every row (default: US)")
    args = parser.parse_args()

    df = ingest(
        input_path=args.input,
        region=args.region,
        spotify_client_id=os.environ.get("SPOTIFY_CLIENT_ID"),
        spotify_client_secret=os.environ.get("SPOTIFY_CLIENT_SECRET"),
        genius_token=os.environ.get("GENIUS_ACCESS_TOKEN"),
        lastfm_api_key=os.environ.get("LASTFM_API_KEY"),
    )
    out_path = save_to_csv(df)
    log.info("Saved %d rows to %s", len(df), out_path)


if __name__ == "__main__":
    main()
