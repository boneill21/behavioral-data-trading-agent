"""
GDELT BigQuery Backfill: Daily News Tone Without the DOC API
------------------------------------------------------------------

Pulls daily average news tone and article volume straight from the
`gdelt-bq.gdeltv2.gkg_partitioned` public BigQuery dataset, as an
alternative to the DOC-API scraping this replaced (news_backfill.py,
removed once this module superseded it).

WHY THIS EXISTS: the GDELT DOC API rate-limits this project into
uselessness. Measured 2026-08-12: a single year-chunk burned ~10
minutes across 4 retries and returned nothing, and an 8-minute run of
the weekly VADER backfill completed ZERO weeks. The 429 body reads
"Please limit requests to one every 5 seconds" while this project
already spaces requests at 30s — so it is not a politeness problem
that better client behaviour can fix, and adding a browser User-Agent
(tested, since that fixed Cboe's CDN) changes nothing. GDELT's own
guidance for high-volume use is to stop using the DOC API and query
the bulk datasets instead. That is what this module does: one SQL
query replaces thousands of throttled HTTP requests, and there is no
rate limit to work around.

>>> READ THIS FIRST — NOT THE SAME INSTRUMENT AS THE OLD DOC-API TONE <<<
  The DOC API's `timelinetone` mode returns tone for a keyword query
  (this project used `sourcecountry:US`). The GKG table has no
  equivalent source-country column, so this module aggregates tone
  across ALL articles GDELT monitored that day, unfiltered. Same
  underlying corpus, different slice of it.

  Its metrics are therefore written under DIFFERENT names —
  `avg_tone_bq` / `volume_bq`, not `avg_tone` / `volume_pct` — so the
  two never silently blend into one column. This follows the same rule
  features/news_reconcile.py already applies to GDELT-vs-VADER: when
  two series measure a related-but-differently-sampled thing, they stay
  as separate columns and the model decides how to weight them, rather
  than a hardcoded formula guessing. Blending them would put a
  discontinuity at the join date that reads as a real shift in news
  sentiment.

  Practically, the BigQuery series is the better one: it covers
  2015-02 to present UNIFORMLY, with none of the DOC API version's
  multi-year holes (`avg_tone` is entirely missing for 2023 and 2024 —
  exactly the years inside this project's feature window). Once this
  has run, prefer `gdelt_bq_avg_tone` and treat the DOC API columns as
  legacy.

WHAT IT DOES NOT REPLACE: dataCollection/backfills/news_vader_backfill.py. That module
scores article TITLES with VADER so the historical signal is directly
comparable to the live pipeline's VADER columns. The GKG table has no
article titles (it has URLs, themes, and GDELT's own tone), so VADER
scoring cannot be reproduced from BigQuery. Keep that backfill for the
VADER series; use this one for tone.

READ THIS FIRST (cost — this is a metered resource):
  - BigQuery's free tier / sandbox allows 1TB of query processing per
    month, no credit card. GDELT is large enough that a careless query
    can consume that in one run, so this module is built to make cost
    visible BEFORE spending it:
      * --dry-run estimates bytes scanned WITHOUT running the query or
        consuming any quota. Always run this first.
      * queries are chunked by year and each chunk is estimated
        separately, so you see the total before committing.
      * --max-gb (default 200) aborts rather than running a query set
        that would scan more than you expected.
  - The PARTITION FILTER is what keeps this affordable. Querying
    `gkg_partitioned` with a `_PARTITIONTIME` range prunes to just
    those days; without it, every query scans the entire multi-TB
    table. Only the columns actually needed are selected, for the same
    reason — BigQuery bills on columns scanned, so `SELECT *` here
    would be very expensive.

Setup (one-time, and it needs YOUR Google account — it cannot be done
for you):
  1. Create a project at https://console.cloud.google.com/ — the
     BigQuery sandbox requires no credit card and no billing account.
  2. Install the gcloud CLI:  https://cloud.google.com/sdk/docs/install
  3. Authenticate for local libraries to use:
         gcloud auth application-default login
     (Alternatively, set GOOGLE_APPLICATION_CREDENTIALS to a service
     account key file.)
  4. Tell this module which project to bill the query to, either:
         export GCP_PROJECT=your-project-id
     or pass --project your-project-id
     (Public datasets are free to READ, but every query must be
     attributed to some project of yours.)

Usage:
    python -m dataCollection.backfills.gdelt_bq_backfill --dry-run          # estimate only, no quota used
    python -m dataCollection.backfills.gdelt_bq_backfill                    # run it
    python -m dataCollection.backfills.gdelt_bq_backfill --start 2021-08-01 --end 2026-08-13

Output: merged into data/news_historical_daily.csv under the
`avg_tone_bq` / `volume_bq` metric names, via the merge-don't-overwrite
writer below, so a partial run can never destroy existing history.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import sys

import pandas as pd

from pathlib import Path

from ..paths import DATA_DIR

log = logging.getLogger(__name__)

GKG_TABLE = "gdelt-bq.gdeltv2.gkg_partitioned"
# GDELT 2.0 (and the partitioned GKG table) start here.
GDELT_V2_START = dt.date(2015, 2, 19)
DEFAULT_MAX_GB = 200.0

# V2Tone is a comma-separated string; field 0 is the average tone of
# the document, which is the value this project's `avg_tone` uses.
QUERY_TEMPLATE = """
SELECT
  DATE(_PARTITIONTIME) AS date,
  AVG(CAST(SPLIT(V2Tone, ',')[OFFSET(0)] AS FLOAT64)) AS avg_tone,
  COUNT(*) AS article_count
FROM `{table}`
WHERE _PARTITIONTIME >= TIMESTAMP('{start}')
  AND _PARTITIONTIME < TIMESTAMP('{end}')
  AND V2Tone IS NOT NULL
  AND V2Tone != ''
GROUP BY date
ORDER BY date
"""


def _year_chunks(start: dt.date, end: dt.date) -> list[tuple[dt.date, dt.date]]:
    """One chunk per calendar year — bounds the bytes scanned (and the
    blast radius of a mistake) per query."""
    chunks = []
    chunk_start = start
    while chunk_start < end:
        chunk_end = min(dt.date(chunk_start.year + 1, 1, 1), end)
        chunks.append((chunk_start, chunk_end))
        chunk_start = chunk_end
    return chunks


def _client(project: str | None):
    from google.cloud import bigquery

    project = project or os.environ.get("GCP_PROJECT")
    if not project:
        raise SystemExit(
            "No GCP project set. Pass --project YOUR_PROJECT_ID or set "
            "GCP_PROJECT. Public datasets are free to read, but BigQuery "
            "still attributes every query to one of your projects. See this "
            "module's docstring for one-time setup."
        )
    try:
        return bigquery.Client(project=project)
    except Exception as exc:
        raise SystemExit(
            f"Could not create a BigQuery client ({type(exc).__name__}: {exc}).\n"
            "Most likely you have not authenticated yet. Run:\n"
            "    gcloud auth application-default login\n"
            "See this module's docstring for full setup."
        ) from exc


def estimate_bytes(client, sql: str) -> int:
    """Dry-run a query: returns bytes it WOULD scan, without running it
    or consuming any quota."""
    from google.cloud import bigquery

    job = client.query(
        sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    )
    return job.total_bytes_processed


def backfill(
    start: dt.date,
    end: dt.date,
    project: str | None = None,
    dry_run: bool = False,
    max_gb: float = DEFAULT_MAX_GB,
) -> pd.DataFrame:
    client = _client(project)
    chunks = _year_chunks(start, end)

    # Estimate everything FIRST, so a run that would blow the free tier
    # is refused before any of it executes.
    sqls, total_bytes = [], 0
    for chunk_start, chunk_end in chunks:
        sql = QUERY_TEMPLATE.format(
            table=GKG_TABLE, start=chunk_start.isoformat(), end=chunk_end.isoformat()
        )
        sqls.append((chunk_start, chunk_end, sql))
        chunk_bytes = estimate_bytes(client, sql)
        total_bytes += chunk_bytes
        log.info(
            "%s..%s would scan %.2f GB", chunk_start, chunk_end, chunk_bytes / 1e9
        )

    total_gb = total_bytes / 1e9
    log.info(
        "TOTAL: %.2f GB across %d chunk(s) — %.1f%% of a 1TB monthly free tier",
        total_gb, len(chunks), 100 * total_gb / 1000,
    )

    if dry_run:
        log.info("--dry-run: nothing executed, no quota consumed.")
        return pd.DataFrame(columns=["date", "metric", "value"])

    if total_gb > max_gb:
        raise SystemExit(
            f"Refusing to run: {total_gb:.1f} GB exceeds --max-gb {max_gb:g}. "
            "Narrow the date range, or raise the limit deliberately."
        )

    frames = []
    for i, (chunk_start, chunk_end, sql) in enumerate(sqls, start=1):
        log.info("[%d/%d] Querying %s..%s", i, len(sqls), chunk_start, chunk_end)
        frame = client.query(sql).to_dataframe()
        if frame.empty:
            log.warning("  no rows returned for %s..%s", chunk_start, chunk_end)
            continue
        log.info("  %d days returned", len(frame))
        frames.append(frame)

    if not frames:
        log.error("No data returned for any chunk — nothing to save.")
        return pd.DataFrame(columns=["date", "metric", "value"])

    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = combined["date"].astype(str)

    # Long format, matching news_historical_daily.csv. Distinct metric
    # names on purpose — see the module docstring.
    tone = combined[["date", "avg_tone"]].rename(columns={"avg_tone": "value"})
    tone["metric"] = "avg_tone_bq"
    volume = combined[["date", "article_count"]].rename(
        columns={"article_count": "value"}
    )
    volume["metric"] = "volume_bq"
    return pd.concat([tone, volume], ignore_index=True)[["date", "metric", "value"]]


def save_to_csv(df: pd.DataFrame, output_dir: str | Path = DATA_DIR) -> Path:
    """
    Writes the long (date, metric, value) table, MERGING with whatever is
    already on disk rather than overwriting it.

    WHY THIS MERGES: a run routinely comes back with only some of its year
    chunks — BigQuery can be capped by --max-gb, and the DOC-API collector
    this replaced was rate-limited hard enough that 429s persisted for 10+
    minutes. Because this file used to be rewritten in full, a partly
    successful re-run would REPLACE years of previously-fetched history
    with whatever the current run happened to get, so re-running to fill
    one gap could destroy six good years. That exact failure mode has
    already cost this project data twice.

    Merge semantics: keyed on (date, metric), a freshly-fetched value wins
    over a stored one — so re-running still repairs or updates anything
    already present — and any (date, metric) this run did not return keeps
    its stored value. A run that collected nothing is refused outright.

    Previously lived in dataCollection/news_backfill.py, which was removed
    once BigQuery superseded its DOC-API scraping; this was the only part
    of that module still in use.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "news_historical_daily.csv"

    if df.empty:
        log.error(
            "Refusing to write %s: this run collected no rows and writing "
            "it would destroy existing history. File left untouched.",
            out_path,
        )
        return out_path

    combined = df
    if out_path.exists():
        try:
            stored = pd.read_csv(out_path)
            stored["date"] = stored["date"].astype(str)
            before = len(stored)
            # Fresh rows last so drop_duplicates(keep="last") prefers them.
            combined = pd.concat([stored, df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["date", "metric"], keep="last")
            log.info(
                "Merged with existing file: %d stored rows + %d fetched -> %d "
                "(%d preserved from disk)",
                before, len(df), len(combined), len(combined) - len(df),
            )
        except Exception as exc:                                  # noqa: BLE001
            # REFUSE, don't fall back to writing this run's rows alone. The
            # inherited version did exactly that, which silently discarded
            # every stored row the moment a read failed — the same
            # destructive fallback that had to be removed from
            # sentiment_proxies_source.py after it wiped 259 weeks.
            log.error(
                "Could not merge with existing %s (%s: %s). REFUSING to write, "
                "because writing this run's %d rows alone would discard the "
                "stored history. File left untouched.",
                out_path, type(exc).__name__, exc, len(df),
            )
            return out_path

    combined = combined.sort_values(["metric", "date"])
    combined.to_csv(out_path, index=False)
    return out_path


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="Backfill daily GDELT news tone from BigQuery (no DOC API "
                    "rate limits). Run with --dry-run first to see the cost."
    )
    parser.add_argument("--start", type=dt.date.fromisoformat, default=GDELT_V2_START)
    parser.add_argument("--end", type=dt.date.fromisoformat, default=dt.date.today())
    parser.add_argument("--project", default=None, help="GCP project id (or set GCP_PROJECT)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Estimate bytes scanned without running the query.")
    parser.add_argument("--max-gb", type=float, default=DEFAULT_MAX_GB,
                        help=f"Abort if the run would scan more than this (default {DEFAULT_MAX_GB:g}).")
    args = parser.parse_args()

    if args.start < GDELT_V2_START:
        log.warning("Clamping start to GDELT 2.0's first day, %s", GDELT_V2_START)
        args.start = GDELT_V2_START

    frame = backfill(args.start, args.end, args.project, args.dry_run, args.max_gb)
    if frame.empty:
        return
    out_path = save_to_csv(frame)
    log.info("Saved %d rows to %s", len(frame), out_path)


if __name__ == "__main__":
    main()
