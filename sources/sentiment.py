"""
Shared VADER Sentiment Scorer
--------------------------------

NOTE ON NAMING: VADER (Valence Aware Dictionary and sEntiment Reasoner)
is NOT a hosted API — it's a local, lexicon-based sentiment model that
ships as the `vaderSentiment` Python package and runs entirely offline.
There's no API key, no network call, and no rate limit for this module
specifically — it's just a function call. (This is actually convenient:
unlike every other source module here, it can never 403/429/timeout.)

Used by source modules that return raw, unscored text — Reddit/Twitter
posts, for example — where no sentiment is already computed server-side.
news_source.py and finance_news_source.py do NOT use this: both
APITube and marketaux already return a per-article sentiment score
computed on the full article body, which is more informative than
re-scoring a headline with a general-purpose lexicon, so those modules
use the provider's own score instead. Reach for this one only when the
upstream source hands you plain text and nothing else.

VADER is tuned for short, informal text (social media posts, headlines)
and is a reasonable, well-validated default for that use case — but
like every lexicon-based scorer, it doesn't understand sarcasm, most
double negatives, or non-English text well. Treat compound scores as a
rough signal, not ground truth.

Setup:
    pip install vaderSentiment
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

_analyzer = None

_EMPTY_SCORES = {
    "sentiment_compound": None,
    "sentiment_pos": None,
    "sentiment_neu": None,
    "sentiment_neg": None,
}


def _get_analyzer():
    global _analyzer
    if _analyzer is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        _analyzer = SentimentIntensityAnalyzer()
    return _analyzer


def score_text(text: str | None) -> dict:
    """
    Returns VADER's compound/pos/neu/neg scores for `text`.

    `sentiment_compound` is the single normalized score most callers
    want: -1 (most negative) to +1 (most positive). Returns all-None
    (not a guessed 0.0/neutral) if text is empty/missing or
    vaderSentiment isn't installed, so callers can distinguish "scored
    as neutral" from "couldn't be scored."
    """
    if not text or not text.strip():
        return dict(_EMPTY_SCORES)

    try:
        analyzer = _get_analyzer()
    except ImportError:
        log.error("vaderSentiment not installed. Run: pip install vaderSentiment")
        return dict(_EMPTY_SCORES)

    scores = analyzer.polarity_scores(text)
    return {
        "sentiment_compound": scores["compound"],
        "sentiment_pos": scores["pos"],
        "sentiment_neu": scores["neu"],
        "sentiment_neg": scores["neg"],
    }


def average_compound(scored_texts: list[dict]) -> float | None:
    """
    Averages `sentiment_compound` across a list of score_text() outputs
    (e.g. one per Reddit post about a track), ignoring entries that
    couldn't be scored. Returns None if none of them could be scored —
    never a guessed 0.0.
    """
    values = [
        s["sentiment_compound"]
        for s in scored_texts
        if s.get("sentiment_compound") is not None
    ]
    if not values:
        return None
    return round(sum(values) / len(values), 4)
