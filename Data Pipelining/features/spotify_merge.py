"""
Spotify Merge: Combine Historical + Live Top-50 into One Series
--------------------------------------------------------------------

Feature-engineering step 4 (see build_dataset.py's docstring and the
project README's roadmap): concatenates the historical Spotify Top-50
data (data/top50_historical_ingested.csv, from spotify_backfill.py —
2023-05-18 to 2024-11-27, ingested from a third-party dataset) with
every live daily snapshot (data/top50_YYYY-MM-DD.csv, from
spotify_source.py) into one continuous, schema-consistent series.

READ THIS FIRST:
  - There is a REAL, PERMANENT GAP between the two eras: the
    historical dataset ends 2024-11-27 (the day Spotify deprecated
    third-party playlist access — see chart_source.py's docstring),
    and live collection via kworb.net only started 2026-07-25. Nothing
    exists for that ~20-month window and nothing can be backfilled for
    it — no source covers it. This script does NOT interpolate across
    the gap; it's simply absent from the output, and any downstream
    time-series work needs to handle that discontinuity explicitly
    (e.g. don't compute a rolling window that silently spans it).
  - Only files matching top50_YYYY-MM-DD.csv are picked up as "live"
    — this deliberately excludes any old/legacy-schema files sitting
    in data/ (e.g. a stray top50_usa_*.csv from before this project's
    column-trimming pass) that wouldn't line up with the current
    schema.
  - `album_type`/`total_tracks` only exist for historical rows (they
    came from the third-party source, not from kworb.net) — left
    blank (NaN) for live rows rather than dropped, since they're
    still genuinely useful columns for the rows that do have them.
  - DUPLICATE KEYS ARE COALESCED COLUMN-WISE, NOT DE-DUPLICATED
    ROW-WISE, AND THIS DISTINCTION COST A REAL FEATURE. The key is
    (snapshot_date, region, rank). The original design assumed the
    eras could not overlap and kept the first whole row as a safety
    net; adding the Kaggle source (2017-2026, spanning both other
    eras) made overlap the normal case, and keeping whole rows then
    silently discarded whichever source lost. MEASURED 2026-09-11 on
    the 27,799 overlapping historical/Kaggle keys, the two sources are
    COMPLEMENTARY rather than ranked:

        kaggle only : streams 100%, days_on_chart 100%, peak_rank 100%
        hist. only  : popularity 100%, explicit 100%, duration_ms 100%,
                      album_name 78%
        near-tie    : energy_final / valence_final (60% vs 64%)

    Because the historical era won, `streams` was absent from every
    overlapping day — which is why `streams_sum` had only 137 of 365
    days in 2023 and 38 of 366 in 2024 while the raw Kaggle ingest had
    all of them at 100%. That gap sat inside the test window of every
    model evaluation and produced a spurious apparent signal (see
    Model/docs/EXPERIMENTS.md). `groupby(...).first()` skips nulls, so
    the fix is one call: highest-priority non-null wins PER COLUMN.
  - SOURCE PRIORITY IS STILL live > historical > kaggle, set purely by
    the order frames are appended below. It now only decides which
    value wins when two sources both have one, not whether a column
    survives at all.
  - `era` NAMES THE PRIORITY WINNER, `era_contributors` NAMES EVERY
    SOURCE THAT FED THE ROW. After a coalesce a single row can draw
    `streams` from Kaggle and `popularity` from the historical dump, so
    `era` alone would misreport provenance. The two columns are equal
    for rows that never had a duplicate.

Output: data/top50_full_history.csv — one consolidated file, sorted by
(snapshot_date, region, rank), rewritten in full each run.

Setup:
    pip install pandas   (already a dependency)
    Run dataCollection/backfills/spotify_backfill.py at least once first (needs
    data/top50_historical_ingested.csv to exist).

    Run standalone (from "Data Pipelining/"): python -m features.spotify_merge
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd
from dataCollection.helpers.track_cache import fill_from_cache, load_cache

from .paths import DATA_DIR

log = logging.getLogger(__name__)


HISTORICAL_PATH = DATA_DIR / "top50_historical_ingested.csv"
KAGGLE_PATH = DATA_DIR / "top50_kaggle_ingested.csv"
LIVE_FILENAME_RE = re.compile(r"^top50_\d{4}-\d{2}-\d{2}\.csv$")


KEY_COLUMNS = ["snapshot_date", "region", "rank"]


def _coalesce_on_key(combined: pd.DataFrame) -> pd.DataFrame:
    """Merge rows sharing a (snapshot_date, region, rank) key COLUMN-WISE.

    `groupby(...).first()` skips nulls, so within each key group the
    highest-priority NON-NULL value wins per column and a lower-priority
    source can still supply a column the winner lacks. See the module
    docstring for why row-level de-duplication was wrong here.
    """
    original_columns = list(combined.columns)
    dupe_mask = combined.duplicated(subset=KEY_COLUMNS, keep=False)
    n_dupes = int(dupe_mask.sum())

    def finish(frame: pd.DataFrame) -> pd.DataFrame:
        return (
            frame[original_columns + ["era_contributors"]]
            .sort_values(KEY_COLUMNS)
            .reset_index(drop=True)
        )

    if not n_dupes:
        combined = combined.copy()
        combined["era_contributors"] = combined["era"]
        return finish(combined)

    dupes = combined[dupe_mask]
    singles = combined[~dupe_mask].copy()
    singles["era_contributors"] = singles["era"]

    grouped = dupes.groupby(KEY_COLUMNS, sort=False, dropna=False)
    coalesced = grouped.first()
    contributors = grouped["era"].agg(lambda s: ",".join(sorted(set(s.dropna()))))

    # Quantify what the previous row-level dedup silently discarded, so a
    # regression in source priority shows up in the log rather than as a
    # quietly emptier column.
    kept_before = (
        dupes.drop_duplicates(subset=KEY_COLUMNS, keep="first")
        .set_index(KEY_COLUMNS)
        .reindex(coalesced.index)
    )
    shared = [c for c in coalesced.columns if c in kept_before.columns]
    rescued = int(
        (coalesced[shared].notna() & kept_before[shared].isna()).to_numpy().sum()
    )
    log.info(
        "Coalesced %d duplicate-key rows into %d merged rows from %d source(s); "
        "recovered %d cell(s) that row-level de-duplication would have dropped.",
        n_dupes, len(coalesced), dupes["era"].nunique(), rescued,
    )

    coalesced["era_contributors"] = contributors
    return finish(
        pd.concat([singles, coalesced.reset_index()], ignore_index=True, sort=False)
    )


def merge_all() -> pd.DataFrame:
    frames = []

    if HISTORICAL_PATH.exists():
        hist = pd.read_csv(HISTORICAL_PATH)
        hist["era"] = "historical_ingested"
        frames.append(hist)
        log.info("Loaded %d historical rows from %s", len(hist), HISTORICAL_PATH)
    else:
        log.warning(
            "%s not found — run `python -m dataCollection.backfills.spotify_backfill` first if "
            "you want historical rows included.",
            HISTORICAL_PATH,
        )

    live_paths = sorted(
        p for p in DATA_DIR.glob("top50_*.csv") if LIVE_FILENAME_RE.match(p.name)
    )
    if not live_paths:
        log.warning("No live top50_YYYY-MM-DD.csv files found in %s", DATA_DIR)

    live_row_count = 0
    for path in live_paths:
        df = pd.read_csv(path)
        df["era"] = "live"
        frames.append(df)
        live_row_count += len(df)
    if live_paths:
        log.info(
            "Loaded %d live daily files (%d total rows)", len(live_paths), live_row_count
        )

    # LOADED LAST ON PURPOSE. De-duplication below keeps the FIRST
    # occurrence of each (snapshot_date, region, rank), so appending the
    # Kaggle rows after the historical and live ones makes them the
    # lowest-priority source. That is what we want: those two carry
    # NLP-estimated audio features (energy/valence/...) that the Kaggle
    # rows do not, so on any overlapping day the richer row survives and
    # the Kaggle row only fills days nothing else covers.
    if KAGGLE_PATH.exists():
        kaggle = pd.read_csv(KAGGLE_PATH)
        kaggle["era"] = "kaggle_ingested"
        frames.append(kaggle)
        log.info("Loaded %d Kaggle-ingested rows from %s", len(kaggle), KAGGLE_PATH)

    if not frames:
        log.warning("Nothing to merge — no historical or live data found.")
        return pd.DataFrame()

    combined = _coalesce_on_key(pd.concat(frames, ignore_index=True, sort=False))

    # APPLY THE TRACK CACHE HERE, NOT AS A ONE-OFF REPAIR. This file is
    # regenerated from its sources every run, so a manual fix would be undone
    # the next time. Doing it at merge time makes the result idempotent:
    #
    #   - empty cells are filled — the daily routine now deliberately leaves
    #     features blank for tracks it has never seen, because Genius 403s
    #     from CI IP ranges (see daily/spotify_source.py);
    #   - genre-prior cells are REPLACED where the cache has a lyric-derived
    #     value, which is what lets a later local `--refresh-weak` propagate
    #     into history instead of stopping at the cache.
    cache = load_cache()
    if not cache.empty:
        before_null = int(combined[["energy_final", "valence_final"]].isna().sum().sum())
        combined, filled = fill_from_cache(combined, cache, overwrite_weak=True)
        log.info(
            "Track cache applied: %d cell(s) filled or upgraded (%d feature cells "
            "were empty beforehand)", filled, before_null,
        )
    return combined


def save_to_csv(df: pd.DataFrame, output_dir: str | Path = DATA_DIR) -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "top50_full_history.csv"
    df.to_csv(out_path, index=False)
    return out_path


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    df = merge_all()
    if df.empty:
        log.warning("Nothing to save.")
        return
    out_path = save_to_csv(df)
    log.info(
        "Saved %d rows to %s (%s to %s)",
        len(df),
        out_path,
        df["snapshot_date"].min(),
        df["snapshot_date"].max(),
    )


if __name__ == "__main__":
    main()
