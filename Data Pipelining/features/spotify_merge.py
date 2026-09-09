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
  - Dedup key is (snapshot_date, region, rank) — the historical and
    live date ranges don't overlap (see the gap above), so no
    duplicates are actually expected; this is a safety net that logs
    loudly if it ever finds one, rather than silently dropping data.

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

    combined = pd.concat(frames, ignore_index=True, sort=False)

    dupes = combined.duplicated(subset=["snapshot_date", "region", "rank"], keep=False)
    if dupes.any():
        log.warning(
            "%d rows share a (snapshot_date, region, rank) key — keeping the "
            "first occurrence. Overlap is EXPECTED now that the Kaggle source "
            "(2017-2026) spans the historical and live ranges; frames are "
            "ordered so the richer source wins. A large count here is normal.",
            dupes.sum(),
        )
    combined = combined.drop_duplicates(
        subset=["snapshot_date", "region", "rank"], keep="first"
    )

    combined = combined.sort_values(["snapshot_date", "region", "rank"]).reset_index(
        drop=True
    )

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
