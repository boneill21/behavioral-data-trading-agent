"""
Daily sources — the six modules the GitHub Actions routine runs every day.

.github/workflows/daily-collection.yml executes build_dataset.py, which
imports exactly this package. A module belongs here only if it is safe to
run unattended on a schedule: it must handle its own missing-key and
rate-limit cases internally and return empty rather than raising, because
one source failing must not take down the other five.

Each writes a dated snapshot (or, for sentiment_proxies_source, merges into
a weekly series) under Data Pipelining/data/.
"""
