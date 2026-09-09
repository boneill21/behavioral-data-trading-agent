"""
Kaggle Charts Ingest: Third-Party Spotify Chart History -> Project Schema
------------------------------------------------------------------------------

Converts a downloaded Kaggle Spotify-charts CSV into this project's
top50 schema, so years of chart history that predate (and post-date)
this project's own collection can be used as features.

WHY THIS EXISTS: live collection only began 2026-07, and the
third-party CSV already ingested by dataCollection/backfills/spotify_backfill.py covers
only 2023-05..2024-11 — leaving Spotify at 77 of 1,185 weeks in the
feature matrix, with a permanent ~20-month hole. This module closes
almost all of it: 2017-01 to 2026-05, ~171,700 US top-50 rows across
3,435 days, including 548 of the 609 gap days.

SUPPORTED SOURCE (default):
    gonzalopezgil/spotify-charts-daily-updated -> charts_songs_daily.csv
    Daily top-200 per country, 2017-01..present, still updated. 42.9M
    rows / ~10.5 GB before filtering; this module keeps only
    country == 'us' and rank <= 50.

    Also readable: dhruvildave/spotify-charts -> charts.csv (2017-2021,
    columns title/artist/region/chart/url). Kept as a fallback because
    it was evaluated first, but it is strictly superseded — same start
    year, stops in 2021, and lacks days_on_chart/peak_rank/release_date.
    Pass --schema dhruvildave to use it.

READ THIS FIRST:
  - TRUNCATED TO TOP 50 ON PURPOSE. Both sources publish a top 200.
    This project's live pipeline is top-50, and features/
    build_feature_matrix.py averages audio/popularity features across
    whatever rows a day has — so a top-200 mean and a top-50 mean are
    different instruments, and mixing them would put a step change in
    every chart feature at the join date. Same reasoning that keeps the
    news signals in separate columns; here the fix is simpler because
    truncating makes them genuinely comparable.
  - NO AUDIO FEATURES ARE PRODUCED. energy/valence/danceability/
    loudness (and popularity/album_name) are left empty: the source has
    no audio data, and this project's own values come from
    dataCollection/helpers/feature_estimation.py's lyrics/genre NLP, which costs
    minutes PER TRACK and routinely hangs (see spotify_backfill.py's
    docstring on why it needs a hard wall-clock deadline per track).
    Running it over the ~10k unique tracks here would take days.
    What this DOES give immediately is the chart-structure signal —
    rank, streams, days_on_chart, peak_rank, and crucially
    chart_turnover, which build_feature_matrix.py computes from
    track_id churn and which needs no audio data at all.
    To fill audio features later, run estimation over the unique
    track_ids in the output rather than over every row.
  - LOWEST PRIORITY ON OVERLAP. features/spotify_merge.py de-duplicates
    on (snapshot_date, region, rank) keeping the FIRST frame, and loads
    this file last — so live rows and the already-NLP-enriched
    top50_historical_ingested.csv rows both win wherever they overlap.
    That is deliberate: those rows carry audio features these do not.
  - ARTIST SEPARATOR DIFFERS. The source uses 'A|B'; this project uses
    'A, B'. Converted here so downstream string handling is uniform.
  - TRACK IDS ARRIVE AS URIs ('spotify:track:XXX') or URLs; both are
    reduced to the bare id, which is what chart_turnover keys on.

Setup:
    Download the file first (needs a Kaggle account — see README):
        export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)"
        kaggle datasets download -f charts_songs_daily.csv \\
            -p /tmp/dl gonzalopezgil/spotify-charts-daily-updated

    python -m dataCollection.backfills.kaggle_charts_ingest --input /tmp/dl/charts_songs_daily.csv

Output: data/top50_kaggle_ingested.csv
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd
from ..paths import DATA_DIR

log = logging.getLogger(__name__)

OUTPUT_PATH = DATA_DIR / "top50_kaggle_ingested.csv"
CHUNK_ROWS = 2_000_000
MAX_RANK = 50

SOURCE_TAG = {
    "gonzalopezgil": "kaggle:gonzalopezgil/spotify-charts-daily-updated",
    "dhruvildave": "kaggle:dhruvildave/spotify-charts",
}

# Columns this project's top50 files use, in order.
TARGET_COLUMNS = [
    "snapshot_date", "region", "rank", "track_id", "track_name", "artists",
    "days_on_chart", "peak_rank", "streams", "album_name", "release_date",
    "popularity", "chart_source",
]

_ID_RE = re.compile(r"(?:spotify:track:|open\.spotify\.com/track/)([A-Za-z0-9]+)")


def _track_id(value: object) -> str | None:
    """Bare track id from a spotify: URI or an open.spotify.com URL."""
    if not isinstance(value, str):
        return None
    match = _ID_RE.search(value)
    return match.group(1) if match else None


def _filter_chunk(chunk: pd.DataFrame, schema: str) -> pd.DataFrame:
    if schema == "gonzalopezgil":
        mask = (chunk["country"].astype(str).str.lower() == "us") & (chunk["rank"] <= MAX_RANK)
        return chunk[mask]
    mask = (
        (chunk["region"] == "United States")
        & (chunk["chart"] == "top200")
        & (chunk["rank"] <= MAX_RANK)
    )
    return chunk[mask]


def _map_to_schema(frame: pd.DataFrame, schema: str) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    out["snapshot_date"] = pd.to_datetime(frame["date"]).dt.date.astype(str)
    out["region"] = "US"
    out["rank"] = frame["rank"].astype("Int64")

    if schema == "gonzalopezgil":
        out["track_id"] = frame["uri"].map(_track_id)
        out["track_name"] = frame["track_name"]
        out["artists"] = frame["artist_names"].astype(str).str.replace("|", ", ", regex=False)
        out["days_on_chart"] = pd.to_numeric(frame.get("days_on_chart"), errors="coerce")
        out["peak_rank"] = pd.to_numeric(frame.get("peak_rank"), errors="coerce")
        out["release_date"] = frame.get("release_date")
    else:
        out["track_id"] = frame["url"].map(_track_id)
        out["track_name"] = frame["title"]
        out["artists"] = frame["artist"]
        out["days_on_chart"] = pd.NA
        out["peak_rank"] = pd.NA
        out["release_date"] = pd.NA

    out["streams"] = pd.to_numeric(frame.get("streams"), errors="coerce")
    # Deliberately empty — see docstring on why audio features are not
    # produced here.
    out["album_name"] = pd.NA
    out["popularity"] = pd.NA
    out["chart_source"] = SOURCE_TAG[schema]
    return out[TARGET_COLUMNS]


def ingest(input_path: Path, schema: str) -> pd.DataFrame:
    if not input_path.exists():
        raise SystemExit(f"{input_path} not found — download it first (see docstring).")

    kept = []
    scanned = 0
    for chunk in pd.read_csv(input_path, chunksize=CHUNK_ROWS, low_memory=False):
        scanned += len(chunk)
        selected = _filter_chunk(chunk, schema)
        if not selected.empty:
            kept.append(_map_to_schema(selected, schema))
    if not kept:
        raise SystemExit("No US top-50 rows found — is --schema correct for this file?")

    frame = pd.concat(kept, ignore_index=True)
    frame = frame.sort_values(["snapshot_date", "rank"])
    before = len(frame)
    frame = frame.drop_duplicates(subset=["snapshot_date", "region", "rank"], keep="first")
    if before != len(frame):
        log.warning("Dropped %d duplicate (date, region, rank) rows", before - len(frame))

    log.info(
        "Scanned %d rows -> kept %d US top-%d rows across %d days (%s to %s)",
        scanned, len(frame), MAX_RANK, frame["snapshot_date"].nunique(),
        frame["snapshot_date"].min(), frame["snapshot_date"].max(),
    )
    missing_ids = frame["track_id"].isna().sum()
    if missing_ids:
        log.warning("%d rows (%.1f%%) have no parseable track_id — chart_turnover "
                    "ignores them", missing_ids, 100 * missing_ids / len(frame))
    return frame


def save_to_csv(frame: pd.DataFrame, output_path: Path = OUTPUT_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return output_path


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(
        description="Ingest a Kaggle Spotify-charts CSV into this project's top50 schema.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--schema", choices=sorted(SOURCE_TAG), default="gonzalopezgil")
    args = parser.parse_args()

    frame = ingest(args.input, args.schema)
    out = save_to_csv(frame)
    log.info("Saved %d rows to %s", len(frame), out)


if __name__ == "__main__":
    main()
