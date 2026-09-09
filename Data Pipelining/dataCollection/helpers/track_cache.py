"""
Persistent per-track feature cache — read/lookup side.

WHY THIS IS SHARED LOGIC AND NOT PART OF THE CLI. A song that charts for
200 days is the same song every day, and estimating its features costs a
Genius lyrics fetch plus a Last.fm tag lookup. Measured on the chart
history, tracks repeat ~32x, so estimating per appearance wastes almost
all of the work.

IT ALSO MAKES THE DAILY ROUTINE WORK AT ALL. Genius.com sits behind
Cloudflare bot-protection that 403s cloud/CI IP ranges — every lyrics
lookup fails on GitHub Actions while working fine from a residential IP.
Reading this cache lets the scheduled run reuse features estimated
locally instead of falling back to coarse genre priors for tracks that
have already been measured properly.

The write side (seeding, estimating, applying) stays in
dataCollection/utility/track_feature_cache.py, which is the CLI.
"""

from __future__ import annotations

import logging
import os

from pathlib import Path

import pandas as pd

from ..paths import DATA_DIR

log = logging.getLogger(__name__)


CACHE_PATH = DATA_DIR / "track_features_cache.csv"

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



def _strength(series) -> pd.Series:
    """True where a cache row was estimated WITH lyrics."""
    return series.isin([True, "True"])


def fill_from_cache(
    frame: pd.DataFrame, cache: pd.DataFrame, overwrite_weak: bool = False
) -> tuple[pd.DataFrame, int]:
    """
    Fills feature cells from the cache. Returns (frame, n_filled).

    By default only EMPTY cells are filled — an existing value is never
    disturbed.

    overwrite_weak=True additionally REPLACES values on rows that were
    estimated without lyrics (lyrics_found False, i.e. coarse genre priors)
    when the cache now holds a lyric-derived value for that track. Without
    this the pipeline cannot self-heal: a track that charted before it was
    ever estimated locally keeps its genre prior forever, because the prior
    is a value and the default fill skips non-empty cells. Measured
    2026-09-09 that was 13,088 rows across 116 tracks.

    A weak cache row never overwrites anything — only strong beats weak.
    """
    if cache.empty:
        return frame, 0
    by_id, by_text = _lookup_frames(cache)

    keys = pd.Series(
        [text_key(t, a) for t, a in zip(frame.get("track_name"), frame.get("artists"))],
        index=frame.index,
    )
    ids = frame["track_id"] if "track_id" in frame.columns else pd.Series(pd.NA, index=frame.index)

    # Which rows are candidates for replacement (weak) and which cache rows
    # are strong enough to justify it.
    row_is_weak = (
        frame["lyrics_found"].isin([False, "False"])
        if "lyrics_found" in frame.columns
        else pd.Series(False, index=frame.index)
    )
    strong_id = _strength(by_id["lyrics_found"]) if "lyrics_found" in by_id.columns else None
    strong_text = _strength(by_text["lyrics_found"]) if "lyrics_found" in by_text.columns else None
    cand_strong = pd.Series(False, index=frame.index)
    if strong_id is not None:
        from_id_strong = ids.map(strong_id)
        from_text_strong = keys.map(strong_text)
        cand_strong = from_id_strong.where(from_id_strong.notna(), from_text_strong).fillna(False).astype(bool)

    filled = 0
    for col in CACHED_COLUMNS:
        if col not in frame.columns:
            frame[col] = pd.NA
        # track_id first (unambiguous), then the text key.
        from_id = ids.map(by_id[col]) if col in by_id.columns else pd.Series(pd.NA, index=frame.index)
        from_text = keys.map(by_text[col]) if col in by_text.columns else pd.Series(pd.NA, index=frame.index)
        candidate = from_id.where(from_id.notna(), from_text)

        target = frame[col].isna()
        if overwrite_weak:
            target = target | (row_is_weak & cand_strong)
        applying = target & candidate.notna()
        frame.loc[applying, col] = candidate[applying]
        filled += int(applying.sum())
    return frame, filled


class CacheLookup:
    """Prebuilt track_id / text_key indexes for per-track lookups.

    Built once per run. `get` returns the cached feature dict for a track
    or None, preferring track_id (unambiguous) over the normalized
    artist::title key.
    """

    def __init__(self, cache: pd.DataFrame | None = None):
        self._cache = load_cache() if cache is None else cache
        self._by_id, self._by_text = (
            _lookup_frames(self._cache) if not self._cache.empty else (None, None)
        )

    def __len__(self) -> int:
        return len(self._cache)

    @staticmethod
    def lyrics_reachable() -> bool:
        """False on CI, where Genius's Cloudflare layer 403s every request.

        Not an attempt to work around that block — the opposite. The call is
        known to fail from these IP ranges, so making it only costs ~1.4s per
        track and floods the log. Locally it succeeds, so it is still worth
        trying there to upgrade a genre-prior-only cache entry.
        """
        return not os.environ.get("CI")

    def get(self, track_id: object, track_name: object, artist: object,
            weak_ok: bool | None = None) -> dict | None:
        if self._by_id is None:
            return None
        row = None
        if track_id is not None and track_id in self._by_id.index:
            row = self._by_id.loc[track_id]
        else:
            key = text_key(track_name, artist)
            if key in self._by_text.index:
                row = self._by_text.loc[key]
        if row is None:
            return None
        # A row only counts as usable if it was actually measured.
        if pd.isna(row.get(PRESENCE_COLUMN)):
            return None

        # A "weak" row was estimated WITHOUT lyrics — genre priors only. It is
        # no better than what a failed lookup would produce, so where a fresh
        # lyrics fetch could actually succeed (i.e. not on CI) prefer to retry
        # rather than lock the coarse value in. On CI the retry is guaranteed
        # to 403, so the cached value is served instead.
        if weak_ok is None:
            weak_ok = not self.lyrics_reachable()
        if not weak_ok and row.get("lyrics_found") in (False, "False"):
            return None

        return {c: (None if pd.isna(row.get(c)) else row.get(c)) for c in CACHED_COLUMNS}
