"""
Utility — run occasionally, by hand, for a specific purpose.

  market_source.py       LABEL SIDE, NOT A FEATURE. Daily total-return
                         prices feeding labels/. Deliberately manual and
                         its output is gitignored: prices are re-pullable
                         at any time, and keeping them out of the feature
                         pipeline is what keeps the research question from
                         becoming a tautology.
  track_feature_cache.py persistent per-track audio-feature cache, so a
                         song charting on 200 days is estimated once.
"""
