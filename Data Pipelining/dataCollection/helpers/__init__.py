"""
Helpers — shared logic with no output of their own.

Nothing here writes to data/ or is meant to be run. These are imported by
the daily sources and the backfills:

  sentiment.py           VADER scoring, used by 5 collectors so that every
                         text signal is scored the same way.
  feature_estimation.py  lyrics/genre NLP that stands in for the Spotify
                         audio-features endpoint deprecated in Nov 2024.
  chart_source.py        chart scraping and track-metadata lookup.
"""
