"""
Track Feature Cache: Estimate Each Song Once, Reuse It Forever
--------------------------------------------------------------------

A persistent, cross-run library of NLP-estimated audio features keyed
by song, so a track that has already been measured is never looked up
again — in this run, in a later run, or in a different dataset.

WHY THIS EXISTS: chart data is enormously redundant. Across
data/top50_full_history.csv there are 173,450 rows but only 5,297
unique (track, artist) pairs — a factor of 32.7. Songs also chart for
months and recur across years, so the same handful of tracks reappears
constantly.

dataCollection/helpers/feature_estimation.py already has an EstimationCache, but it is
IN-MEMORY AND PER-RUN: it stops one 50-track batch from looking up the
same artist twice, then is discarded. dataCollection/backfills/spotify_backfill.py goes
further and estimates once per unique (track, artist) pair within one
file, checkpointing as it goes — but that checkpoint belongs to that
one backfill of that one file. Nothing carried a measured song from one
ingest into the next, so every new dataset re-paid the full cost.

This module is that missing layer.

READ THIS FIRST:
  - IT CACHES OUTCOMES, NOT INTERMEDIATE SIGNALS. What is stored is the
    consolidated per-track result (energy/danceability/loudness/valence
    _final, plus lyrics_found/genre_tags/audio_features_source) rather
    than raw lyrics text or tag lists. That is what every downstream
    consumer actually reads, it is far smaller, and it means a cache hit
    costs zero network calls rather than merely fewer.
  - KEYED ON track_id FIRST, NORMALIZED artist::title SECOND. track_id
    is stable and unambiguous, but it is not always present (only ~71%
    of the original historical ingest resolved one — see
    spotify_backfill.py). The text key is lowercased and stripped so
    trivial punctuation/casing differences still hit. Both keys are
    written for every entry, so a row with either identifier can match.
  - NEGATIVE RESULTS ARE CACHED TOO. A track whose lyrics Genius does
    not have is recorded as attempted-and-empty, not omitted. Omitting
    it would mean every future run retries the tracks most likely to
    fail — which, given Genius blocks cloud IPs and times out
    routinely, is exactly the expensive case. `estimated_at` records
    when the attempt happened so a deliberate re-try is still possible.
  - APPLYING THE CACHE NEVER OVERWRITES REAL DATA. fill_from_cache()
    only writes into cells that are currently empty. A row that already
    carries features — from the live pipeline, or from an earlier
    NLP run — keeps them.
  - SEEDING IS FREE AND SHOULD BE RUN FIRST. --seed harvests every
    already-measured row this project has produced into the cache
    without a single network call. Measured 2026-08-13: that recovers
    233 tracks / 20,148 rows that had been left empty purely because
    the same song was measured under a different era, taking weeks with
    at least one measured track from 77 to 467.

Usage:
    python -m dataCollection.utility.track_feature_cache --status
    python -m dataCollection.utility.track_feature_cache --seed
    python -m dataCollection.utility.track_feature_cache --apply data/top50_kaggle_ingested.csv
    python -m dataCollection.utility.track_feature_cache --estimate --limit 200   # needs API keys

Output: data/track_features_cache.csv
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
from pathlib import Path

import pandas as pd
from ..paths import DATA_DIR

log = logging.getLogger(__name__)


CACHE_PATH = DATA_DIR / "track_features_cache.csv"
FULL_HISTORY_PATH = DATA_DIR / "top50_full_history.csv"

# The consolidated outcome columns downstream code reads.
CACHED_COLUMNS = [
    "energy_final",
    "danceability_final",
    "loudness_final",
    "valence_final",
    "lyrics_found",
    "genre_tags",
    "audio_features_source",
]
CACHE_COLUMNS = ["text_key", "track_id", *CACHED_COLUMNS, "estimated_at"]

# A row counts as measured if this is present.
PRESENCE_COLUMN = "energy_final"


def text_key(track_name: object, artist: object) -> str:
    """Normalized artist::title key — the fallback when track_id is
    absent. Lowercased and stripped so casing/whitespace noise still
    matches."""
    return f"{str(artist).strip().lower()}::{str(track_name).strip().lower()}"


def load_cache() -> pd.DataFrame:
    if not CACHE_PATH.exists():
        return pd.DataFrame(columns=CACHE_COLUMNS)
    frame = pd.read_csv(CACHE_PATH)
    for col in CACHE_COLUMNS:
        if col not in frame.columns:
            frame[col] = pd.NA
    return frame[CACHE_COLUMNS]


def save_cache(cache: pd.DataFrame) -> Path:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache = cache.drop_duplicates(subset=["text_key"], keep="last")
    cache.sort_values("text_key").to_csv(CACHE_PATH, index=False)
    return CACHE_PATH


def _lookup_frames(cache: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(by_track_id, by_text_key) lookup tables, each de-duplicated."""
    by_id = cache[cache.track_id.notna()].drop_duplicates("track_id").set_index("track_id")
    by_text = cache.drop_duplicates("text_key").set_index("text_key")
    return by_id, by_text


def seed_from_history(path: Path = FULL_HISTORY_PATH) -> pd.DataFrame:
    """Harvests every already-measured row into cache entries. Pure
    bookkeeping — no network calls."""
    if not path.exists():
        raise SystemExit(f"{path} not found — run `python -m features.spotify_merge` first.")
    frame = pd.read_csv(path, low_memory=False)
    measured = frame[frame[PRESENCE_COLUMN].notna()].copy()
    if measured.empty:
        log.warning("No measured rows found in %s", path)
        return load_cache()

    measured["text_key"] = [
        text_key(t, a) for t, a in zip(measured.track_name, measured.artists)
    ]
    # Keep one row per song; later rows win (they are the more recent
    # measurement of the same track).
    harvested = measured.drop_duplicates("text_key", keep="last")

    entries = pd.DataFrame({"text_key": harvested.text_key})
    entries["track_id"] = harvested.get("track_id")
    for col in CACHED_COLUMNS:
        entries[col] = harvested[col] if col in harvested.columns else pd.NA
    entries["estimated_at"] = dt.date.today().isoformat()

    cache = load_cache()
    known = set(cache.text_key)
    new = entries[~entries.text_key.isin(known)]
    combined = pd.concat([cache, new], ignore_index=True)
    log.info(
        "Seeded %d new track(s) from %d measured rows (cache: %d -> %d)",
        len(new), len(measured), len(cache), len(combined),
    )
    return combined


def fill_from_cache(frame: pd.DataFrame, cache: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Fills empty feature cells from the cache. Returns (frame, n_filled).
    Never overwrites a cell that already has a value.
    """
    if cache.empty:
        return frame, 0
    by_id, by_text = _lookup_frames(cache)

    keys = pd.Series(
        [text_key(t, a) for t, a in zip(frame.get("track_name"), frame.get("artists"))],
        index=frame.index,
    )
    ids = frame["track_id"] if "track_id" in frame.columns else pd.Series(pd.NA, index=frame.index)

    filled = 0
    for col in CACHED_COLUMNS:
        if col not in frame.columns:
            frame[col] = pd.NA
        missing = frame[col].isna()
        if not missing.any():
            continue
        # track_id first (unambiguous), then the text key.
        from_id = ids.map(by_id[col]) if col in by_id.columns else pd.Series(pd.NA, index=frame.index)
        from_text = keys.map(by_text[col]) if col in by_text.columns else pd.Series(pd.NA, index=frame.index)
        candidate = from_id.where(from_id.notna(), from_text)
        applying = missing & candidate.notna()
        frame.loc[applying, col] = candidate[applying]
        filled += int(applying.sum())
    return frame, filled


def missing_tracks(path: Path = FULL_HISTORY_PATH, cache: pd.DataFrame | None = None) -> pd.DataFrame:
    """Unique (track, artist) pairs with no features and no cache entry
    — i.e. the genuine remaining estimation workload."""
    cache = load_cache() if cache is None else cache
    frame = pd.read_csv(path, low_memory=False)
    frame["text_key"] = [text_key(t, a) for t, a in zip(frame.track_name, frame.artists)]
    unmeasured = frame[frame[PRESENCE_COLUMN].isna()]
    unique = unmeasured.drop_duplicates("text_key")
    return unique[~unique.text_key.isin(set(cache.text_key))][
        ["text_key", "track_id", "track_name", "artists", "album_name"]
    ]


def estimate_missing(limit: int | None, delay: float = 0.5) -> pd.DataFrame:
    """
    Estimates features for tracks not yet in the cache and writes each
    result straight in, so an interrupted run keeps everything it got.
    Requires GENIUS_ACCESS_TOKEN and/or LASTFM_API_KEY.
    """
    from dotenv import load_dotenv

    from ..helpers.feature_estimation import EstimationCache, estimate_features

    # Same pattern as spotify_source.py / spotify_backfill.py — the keys
    # live in .env, which nothing loads implicitly.
    load_dotenv()
    genius = os.environ.get("GENIUS_ACCESS_TOKEN")
    lastfm = os.environ.get("LASTFM_API_KEY")
    if not genius and not lastfm:
        raise SystemExit(
            "Neither GENIUS_ACCESS_TOKEN nor LASTFM_API_KEY is set — estimation "
            "would produce nothing. Set at least one in .env (see README)."
        )

    cache = load_cache()
    todo = missing_tracks(cache=cache)
    if limit:
        todo = todo.head(limit)
    log.info("Estimating %d track(s)", len(todo))

    run_cache = EstimationCache()
    rows = []
    for i, row in enumerate(todo.itertuples(index=False), start=1):
        try:
            result = estimate_features(
                row.track_name, row.artists, row.album_name, genius, lastfm,
                run_cache, request_delay_seconds=delay,
            )
        except Exception as exc:  # noqa: BLE001 - unofficial sources
            log.warning("Estimation failed for %r: %s", row.track_name, exc)
            result = {}
        entry = {
            "text_key": row.text_key,
            "track_id": row.track_id,
            # Negative results are recorded, not skipped — see docstring.
            "energy_final": result.get("energy_est"),
            "danceability_final": result.get("danceability_prior"),
            "loudness_final": result.get("loudness_prior"),
            "valence_final": result.get("valence_est"),
            "lyrics_found": result.get("lyrics_found"),
            "genre_tags": result.get("genre_tags"),
            "audio_features_source": "nlp_estimate" if result else "estimation_failed",
            "estimated_at": dt.date.today().isoformat(),
        }
        rows.append(entry)
        if i % 25 == 0:
            save_cache(pd.concat([cache, pd.DataFrame(rows)], ignore_index=True))
            log.info("  %d/%d (checkpointed)", i, len(todo))

    combined = pd.concat([cache, pd.DataFrame(rows)], ignore_index=True)
    save_cache(combined)
    return combined


def report_status():
    cache = load_cache()
    print(f"cache: {len(cache)} track(s) at {CACHE_PATH}")
    if not FULL_HISTORY_PATH.exists():
        return
    frame = pd.read_csv(FULL_HISTORY_PATH, low_memory=False)
    frame["text_key"] = [text_key(t, a) for t, a in zip(frame.track_name, frame.artists)]
    total_tracks = frame.text_key.nunique()
    measured_rows = frame[PRESENCE_COLUMN].notna().sum()
    covered = frame.text_key.isin(set(cache.text_key)).sum()
    print(f"history: {len(frame):,} rows / {total_tracks:,} unique tracks "
          f"({len(frame)/max(total_tracks,1):.1f}x redundancy)")
    print(f"  rows with features now : {measured_rows:,}")
    print(f"  rows a cache hit covers: {covered:,}")
    print(f"  tracks still to estimate: {len(missing_tracks(cache=cache)):,}")


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--seed", action="store_true",
                        help="Harvest already-measured rows into the cache (no network).")
    parser.add_argument("--apply", type=Path,
                        help="Fill a top50-schema CSV's empty feature cells from the cache.")
    parser.add_argument("--estimate", action="store_true",
                        help="Estimate tracks not yet cached (needs API keys).")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.seed:
        save_cache(seed_from_history())
        log.info("Cache saved to %s", CACHE_PATH)
    if args.apply:
        frame = pd.read_csv(args.apply, low_memory=False)
        frame, filled = fill_from_cache(frame, load_cache())
        frame.to_csv(args.apply, index=False)
        log.info("Filled %d cell(s) in %s", filled, args.apply)
    if args.estimate:
        estimate_missing(args.limit)
    if args.status or not any([args.seed, args.apply, args.estimate]):
        report_status()


if __name__ == "__main__":
    main()
