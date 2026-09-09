"""
labels/ — Regime GROUND TRUTH, built ONLY from realized asset prices
--------------------------------------------------------------------------

This package exists to make one invariant structural rather than
remembered:

    features/  ->  ONLY alternative data (mood proxies, Spotify chart
                   mood, Trends, news/VADER sentiment, YouTube).
                   Observable AT prediction time. Feeds
                   data/feature_matrix.csv.

    labels/    ->  ONLY asset-price data. UNKNOWN at prediction time.
                   Feeds data/regime_labels_weekly.csv. Must NEVER be
                   merged into the feature matrix or added to
                   model/regime_features.py's column lists.

The research question is "can consumer/alternative data predict
asset-price regimes?" — if any price-derived column crossed into the
feature side, the model would be partly predicting price movement from
price movement and the question would answer itself. The boundary is a
directory boundary precisely so that violating it requires an import
that is obvious in review.

Modules:
    weekly_prices.py       shared daily->weekly conversion + week
                            convention (used by BOTH axes so they can't
                            drift onto different week definitions)
    confidence_axis.py     risk-ladder spread          -> confidence_score
    control_axis.py        sector dispersion + ^SKEW   -> control_score
    build_regime_labels.py joins both axes, applies the forward shift
                            and thresholds -> the final regime label

Run order (from "Data Pipelining/"):
    python -m dataCollection.utility.market_source          # pull prices first
    python -m labels.build_regime_labels     # runs both axes internally
"""
