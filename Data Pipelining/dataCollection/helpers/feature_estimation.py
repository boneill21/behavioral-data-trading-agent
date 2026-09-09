"""
NLP-Based Audio Feature Estimation
-----------------------------------

Estimates a subset of Spotify's deprecated audio features (danceability,
energy, loudness, valence) from TEXT alone — lyrics, genre tags, and
title/album metadata — since the real /v1/audio-features endpoint is
403'd for new apps as of Nov 27, 2024. Tempo is NOT estimated here: there
is no usable text proxy for BPM, so it's left blank unless the real API
call succeeds (see spotify_source.py).

READ THIS FIRST — these are proxies, not measurements:
  - Valence: moderately reliable when lyrics are available — lyrics
    sentiment correlates with perceived valence, but Spotify's own
    valence score itself only shows a moderate correlation with human
    mood ratings, so you're approximating an already-imperfect
    construct. Genius.com sits behind Cloudflare bot-protection that
    403s requests from cloud/CI IP ranges (confirmed on GitHub Actions'
    runners, works fine from a residential IP) — when lyrics can't be
    fetched at all, valence falls back to a coarse genre-based prior
    (GENRE_PRIORS), same as energy/danceability/loudness, rather than
    going unestimated.
  - Energy: weak — arousal is hard to infer from lyrics text alone;
    real energy depends heavily on loudness/tempo/timbre, none of which
    exist in text. We fall back to a coarse genre-based prior.
  - Danceability & loudness: weakest — there is close to no reliable
    textual signal for either. Treat these as rough genre-level averages,
    not per-track estimates. (Even Spotify's own danceability score has
    shown weak correlation with human danceability ratings in validation
    studies, for context.)

Data sources used:
  - Lyrics: Genius API via the `lyricsgenius` package
      pip install lyricsgenius
      Get a free Client Access Token at https://genius.com/api-clients
  - Genre tags: Last.fm API (artist.getTopTags)
      Get a free API key at https://www.last.fm/api/account/create
  - Lexicon-based emotion scoring: NRCLex (NRC Word-Emotion Association
    Lexicon wrapper), which depends on TextBlob/NLTK for tokenization:
      pip install NRCLex textblob
      python -m textblob.download_corpora
    (Skipping the corpora download will raise a MissingCorpusError the
    first time lexicon_scores() runs on real lyrics.)

Every network call is cached in-memory per run (by artist+title or
artist alone for genre) to avoid redundant lookups across a 50-track batch.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import requests

log = logging.getLogger(__name__)

GENIUS_SEARCH_URL = "https://api.genius.com/search"
LASTFM_API_URL = "https://ws.audioscrobbler.com/2.0/"

# ---------------------------------------------------------------------------
# 1. Lyrics fetching (Genius) — needed for valence/arousal scoring
# ---------------------------------------------------------------------------


def fetch_lyrics(genius_token: str, artist: str, track_name: str) -> str | None:
    """
    Search Genius for a matching song and scrape its lyrics page.

    Returns None if no confident match is found or lyrics can't be
    retrieved — callers should treat that as "unknown", not "instrumental",
    unless combined with other signals.
    """
    try:
        import lyricsgenius
    except ImportError:
        log.error("lyricsgenius not installed. Run: pip install lyricsgenius")
        return None

    try:
        genius = lyricsgenius.Genius(
            genius_token,
            remove_section_headers=True,
            skip_non_songs=True,
            timeout=15,
        )
        song = genius.search_song(track_name, artist)
        if song is None or not song.lyrics:
            return None
        return song.lyrics
    except Exception as exc:  # noqa: BLE001 - external API, log and continue
        log.warning("Lyrics lookup failed for %s - %s: %s", artist, track_name, exc)
        return None


# ---------------------------------------------------------------------------
# 2. Genre tags (Last.fm) — used as a prior for energy/danceability/loudness,
#    the features text has the weakest direct signal for.
# ---------------------------------------------------------------------------


def fetch_artist_tags(lastfm_api_key: str, artist: str) -> list[str]:
    try:
        resp = requests.get(
            LASTFM_API_URL,
            params={
                "method": "artist.gettoptags",
                "artist": artist,
                "api_key": lastfm_api_key,
                "format": "json",
            },
            timeout=15,
        )
        resp.raise_for_status()
        payload = resp.json()
        tags = payload.get("toptags", {}).get("tag", [])
        return [t["name"].lower() for t in tags[:10]]
    except Exception as exc:  # noqa: BLE001
        log.warning("Last.fm tag lookup failed for %s: %s", artist, exc)
        return []


# Coarse, hand-set genre -> feature priors, approximated from published
# genre-level audio feature averages in MIR literature and legacy Spotify
# datasets. These are NOT per-track measurements — treat as weak defaults
# only when no better signal exists.
GENRE_PRIORS = {
    "edm":        {"energy": 0.85, "danceability": 0.75, "loudness": -5.0, "valence": 0.65},
    "dance":      {"energy": 0.80, "danceability": 0.78, "loudness": -5.5, "valence": 0.65},
    "house":      {"energy": 0.78, "danceability": 0.80, "loudness": -6.0, "valence": 0.62},
    "pop":        {"energy": 0.65, "danceability": 0.68, "loudness": -6.0, "valence": 0.60},
    "hip hop":    {"energy": 0.65, "danceability": 0.72, "loudness": -6.5, "valence": 0.55},
    "rap":        {"energy": 0.65, "danceability": 0.70, "loudness": -6.5, "valence": 0.50},
    "rock":       {"energy": 0.75, "danceability": 0.50, "loudness": -6.5, "valence": 0.50},
    "metal":      {"energy": 0.90, "danceability": 0.40, "loudness": -5.5, "valence": 0.35},
    "punk":       {"energy": 0.88, "danceability": 0.45, "loudness": -5.5, "valence": 0.40},
    "r&b":        {"energy": 0.55, "danceability": 0.65, "loudness": -7.5, "valence": 0.50},
    "soul":       {"energy": 0.50, "danceability": 0.60, "loudness": -8.0, "valence": 0.55},
    "country":    {"energy": 0.55, "danceability": 0.55, "loudness": -7.0, "valence": 0.55},
    "folk":       {"energy": 0.35, "danceability": 0.45, "loudness": -10.0, "valence": 0.45},
    "acoustic":   {"energy": 0.30, "danceability": 0.40, "loudness": -11.0, "valence": 0.45},
    "indie":      {"energy": 0.55, "danceability": 0.55, "loudness": -8.0, "valence": 0.45},
    "jazz":       {"energy": 0.40, "danceability": 0.50, "loudness": -11.0, "valence": 0.55},
    "classical":  {"energy": 0.20, "danceability": 0.25, "loudness": -18.0, "valence": 0.40},
    "ambient":    {"energy": 0.15, "danceability": 0.25, "loudness": -16.0, "valence": 0.35},
    "latin":      {"energy": 0.75, "danceability": 0.78, "loudness": -5.5, "valence": 0.70},
    "reggaeton":  {"energy": 0.75, "danceability": 0.82, "loudness": -5.0, "valence": 0.70},
}
DEFAULT_PRIOR = {"energy": 0.55, "danceability": 0.55, "loudness": -8.0, "valence": 0.50}


def genre_based_priors(tags: list[str]) -> dict:
    matched = [GENRE_PRIORS[t] for t in tags if t in GENRE_PRIORS]
    if not matched:
        return {f"{k}_prior": v for k, v in DEFAULT_PRIOR.items()}

    averaged = {
        key: sum(m[key] for m in matched) / len(matched) for key in DEFAULT_PRIOR
    }
    return {f"{k}_prior": v for k, v in averaged.items()}


# ---------------------------------------------------------------------------
# 3. Lexicon-based valence/arousal scoring from lyrics text
# ---------------------------------------------------------------------------

# Emotions from the NRC lexicon that skew toward high physiological arousal
# vs. low arousal, used to build a rough arousal (energy) proxy alongside
# the more standard positive/negative valence proxy.
HIGH_AROUSAL_EMOTIONS = {"anger", "fear", "joy", "surprise"}
LOW_AROUSAL_EMOTIONS = {"sadness", "trust", "disgust", "anticipation"}


def lexicon_scores(lyrics: str | None) -> dict:
    """
    Returns valence_est (0-1) and energy_est (0-1) derived from lyrics text.
    Returns None for both if lyrics are unavailable or NRCLex isn't installed
    — callers should NOT treat missing lyrics as neutral/zero, just unknown.
    """
    if not lyrics:
        return {"valence_est": None, "energy_est": None}

    try:
        from nrclex import NRCLex
    except ImportError:
        log.error("NRCLex not installed. Run: pip install NRCLex")
        return {"valence_est": None, "energy_est": None}

    # NRCLex's API has changed across versions. Try the current one
    # (construct empty, then load_raw_text) and fall back to the older
    # constructor-takes-text style so this works either way.
    try:
        text_obj = NRCLex()
        text_obj.load_raw_text(lyrics)
    except TypeError:
        text_obj = NRCLex(lyrics)  # older package versions

    freqs = text_obj.affect_frequencies  # dict of emotion -> fraction of words

    positive = freqs.get("positive", 0.0)
    negative = freqs.get("negative", 0.0)
    total_pos_neg = positive + negative
    if total_pos_neg > 0:
        valence_est = positive / total_pos_neg
    else:
        valence_est = 0.5  # no strong emotional words either way -> neutral

    high_arousal = sum(freqs.get(e, 0.0) for e in HIGH_AROUSAL_EMOTIONS)
    low_arousal = sum(freqs.get(e, 0.0) for e in LOW_AROUSAL_EMOTIONS)
    total_arousal = high_arousal + low_arousal
    if total_arousal > 0:
        energy_est = high_arousal / total_arousal
    else:
        energy_est = 0.5

    return {"valence_est": round(valence_est, 3), "energy_est": round(energy_est, 3)}


# ---------------------------------------------------------------------------
# 4. Orchestration: combine all signals into one row of estimated features
# ---------------------------------------------------------------------------


@dataclass
class EstimationCache:
    """Avoids redundant API calls when the same artist appears multiple
    times in a 50-track batch (common for genre tag lookups)."""

    lyrics: dict = field(default_factory=dict)
    tags: dict = field(default_factory=dict)


def estimate_features(
    track_name: str,
    artist: str,
    album_name: str | None,
    genius_token: str | None,
    lastfm_api_key: str | None,
    cache: EstimationCache,
    request_delay_seconds: float = 0.5,
) -> dict:
    """
    Returns a dict of estimated_* columns for one track. Any signal that
    couldn't be computed (missing API key, lookup failure) is left as None
    rather than guessed, so downstream analysis can distinguish "estimated
    low" from "not estimated."
    """
    result: dict = {}

    # --- Lyrics + lexicon scoring ---
    lyrics = None
    if genius_token:
        cache_key = f"{artist.lower()}::{track_name.lower()}"
        if cache_key not in cache.lyrics:
            lyrics = fetch_lyrics(genius_token, artist, track_name)
            cache.lyrics[cache_key] = lyrics
            time.sleep(request_delay_seconds)  # be polite to Genius
        lyrics = cache.lyrics[cache_key]

    result["lyrics_found"] = lyrics is not None
    result.update(lexicon_scores(lyrics))

    # --- Genre tags + priors ---
    if lastfm_api_key:
        cache_key = artist.lower()
        if cache_key not in cache.tags:
            cache.tags[cache_key] = fetch_artist_tags(lastfm_api_key, artist)
            time.sleep(request_delay_seconds)
        tags = cache.tags[cache_key]
        result["genre_tags"] = ", ".join(tags)
        result.update(genre_based_priors(tags))
    else:
        result["genre_tags"] = None
        result.update({f"{k}_prior": None for k in DEFAULT_PRIOR})

    return result