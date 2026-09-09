"""
Backfills — one-shot historical collection, run by hand, not on a schedule.

These are slow, rate-limited, or cost money, so none of them belongs in the
daily routine. They are kept (rather than deleted after running) because
their outputs are reproducible artifacts: re-running repairs or extends a
series rather than regenerating it from nothing.

EVERY WRITER HERE MERGES INSTEAD OF OVERWRITING. That is not a style
preference — rewriting one of these files in full has already destroyed
data in this project twice, once in sentiment_proxies_source.py and once in
the GDELT history. A partly-successful re-run must never replace years of
good history with whatever the current run happened to fetch.
"""
