"""
Build the behavioural-guidance parquet consumed by FinAgent.
------------------------------------------------------------

This is the ONLY bridge between the alternative-data pipeline and the trading
agent. It reads `Data Pipelining/data/feature_matrix.csv` and writes
`agent/datasets/guidance/{ASSET}.parquet`.

>>> THE TREATMENT ARM IS THIS FILE'S OUTPUT; THE CONTROL ARM IS ITS ABSENCE <<<

  The two experimental conditions differ by exactly one config line:

      treatment:  guidance_path="datasets/guidance"
      control:    guidance_path=None

  `finagent/data/dataset.py::_load_guidances` returns None for the control arm,
  and `finagent/prompt/helper.py::prepared_tools_params` then renders the
  literal string "There is no guidance today.\n" into the decision prompt.
  Agent code, model, prompts, memory and market inputs are otherwise byte-for-
  byte identical across arms. No code forks. That is the whole experimental
  design, and it lives here.

SCHEMA (fixed by finagent/data/dataset.py:131 — do not change):

    timestamp | sentiment | title | text

  All four columns are required and must be non-null: the loader applies
  `dropna(axis=0, how="any")`, so a single NaN silently DROPS that trading day
  from the treatment arm. A dropped day is not an error — it degrades to the
  control condition for that day while still being counted as treated. Coverage
  is therefore asserted, not assumed, at the bottom of build().

  `finagent/prompt/helper.py` renders each row as:

      Headline: {title}
      Content: {text}
      Sentiment: {sentiment}

THE THIRD ARM IS THE SAME FILE WITH THE THESIS ADDED.
  build() also writes `agent/datasets/guidance_thesis/{ASSET}.parquet`, whose rows
  have the same values and labels, with the text of THESIS_TEXT after the preamble.
  run_arm.py refuses that arm until the text is approved and FROZEN_THESIS_SHA256
  names it.

FEATURE BUNDLE — FREEZE THIS BEFORE LOOKING AT ANY RETURNS.
  BUNDLE below is the fixed set of behavioural features the abstract commits to
  ("a fixed bundle of the available behavioural features"). Verbalisation is the
  one place the analyst's judgement enters the treatment, so it is written out
  explicitly rather than generated, and it must be frozen in week 1 alongside
  the asset and date range.

THE DATA ARE FROZEN TOO, AS ONE SNAPSHOT OF THE FEATURE MATRIX.
  The daily collection (.github/workflows/daily-collection.yml) re-fetches the
  Google Trends history in full on every run, and Trends rescales that whole
  history each time, so rebuilding the matrix changes PAST search values, not
  just new ones. Between the 2026-09-20 and 2026-11-01 fetches the six search
  features correlated only 0.91-0.96 over the study window, and the sentiment
  label below differed on 19% of days. A treatment arm built from "the current
  matrix" would differ with the build date. So build() refuses any matrix but
  FROZEN_MATRIX_SHA256, the one committed in FROZEN_MATRIX_COMMIT.

  Known limitation, stated rather than fixed: each stored value is scaled
  against the whole fetched window, which extends past its own date, so even
  the frozen snapshot is not exactly what was knowable on each day. There is
  no point-in-time archive of Trends to rebuild from.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_MATRIX = REPO_ROOT / "Data Pipelining" / "data" / "feature_matrix.csv"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "datasets" / "guidance"
THESIS_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "datasets" / "guidance_thesis"
THESIS_TEXT = Path(__file__).resolve().parents[1] / "res" / "thesis" / "atwater_confidence_map.txt"

# The study's frozen snapshot of the feature matrix (see the docstring). To
# change it deliberately, commit the new matrix, then update both lines and
# say why in the commit.
FROZEN_MATRIX_COMMIT = "405b8ed"  # 2026-11-01, daily collection through 2026-11-01
FROZEN_MATRIX_SHA256 = "5b4bd0c54ca3931d18f637fad3f9fdf7a0493c7a4c4a020f4d3b9e451ffce799"

# The approved thesis text for the third arm (PREREGISTRATION.md, 2026-11-04).
FROZEN_THESIS_SHA256 = "df0558e39c166e5b73e3138d8184e70943d8eef1dbeefca7109028b020df5efe"


def thesis_sha256() -> str:
    return hashlib.sha256(THESIS_TEXT.read_bytes()).hexdigest()


def matrix_sha256(path: Path = FEATURE_MATRIX) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_frozen(path: Path = FEATURE_MATRIX) -> None:
    digest = matrix_sha256(path)
    if digest != FROZEN_MATRIX_SHA256:
        raise SystemExit(
            f"{path} is not the frozen snapshot (sha256 {digest[:12]}..., expected "
            f"{FROZEN_MATRIX_SHA256[:12]}... from commit {FROZEN_MATRIX_COMMIT}). It was "
            "rebuilt, and a rebuild rescales past search values. Restore it with\n"
            f"    git checkout {FROZEN_MATRIX_COMMIT} -- \"Data Pipelining/data/feature_matrix.csv\"\n"
            "or, to adopt a new snapshot on purpose, update FROZEN_MATRIX_* in this file.")
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "exp" / "trading" / "SPY.py"

# The frozen bundle. (column, human label, how to format the value).
# Chosen to span the four source families — music, search, news tone, social —
# without the lag/rolling derivatives, which are redundant once the agent sees a
# 30-day window of its own.
BUNDLE: list[tuple[str, str, str]] = [
    ("overall_confidence_index",    "Overall consumer confidence index", "{:+.2f}"),
    ("fear_greed_ratio",            "Fear/greed search ratio",           "{:.2f}"),
    ("asset_spectrum_zscore",       "Speculative-asset search z-score",  "{:+.2f}"),
    ("desperation_composite",       "Desperation composite",             "{:+.2f}"),
    ("future_commitment_composite", "Future-commitment composite",       "{:+.2f}"),
    ("escapism_composite",          "Escapism composite",                "{:+.2f}"),
    ("valence_mean",                "Music valence (chart mean)",        "{:.3f}"),
    ("energy_mean",                 "Music energy (chart mean)",         "{:.3f}"),
    ("chart_turnover",              "Music chart turnover",              "{:.3f}"),
    # GDELT tone: the BigQuery series, NOT the DOC API series.
    # `gdelt_avg_tone` (DOC API, sourcecountry:US) is missing all of 2023 and
    # 2024 — 46% coverage inside this study window. `gdelt_bq_avg_tone` (GKG
    # via BigQuery) covers the same days plus those two years, at 98.8%, and is
    # a strict superset: there is no day where the DOC API has tone and the
    # BigQuery series does not. See the rationale in
    # `Data Pipelining/dataCollection/backfills/gdelt_bq_backfill.py`, which
    # says plainly: "prefer gdelt_bq_avg_tone and treat the DOC API columns as
    # legacy."
    #
    # They are NOT blended. The two sample different slices (US-sourced vs.
    # everything GDELT monitored) and have different dispersion (sd 0.229 vs
    # 0.143 over their 553 overlapping days, r=0.686). Splicing them would put
    # a discontinuity at 2025-01 that reads as a real shift in news sentiment.
    ("gdelt_bq_avg_tone",           "News tone (GDELT average)",         "{:+.2f}"),
    # DROPPED: vader_sentiment_compound_mean — 1.6% coverage in this window.
    # It would render "unavailable" on 98% of days, which is prompt noise, not
    # signal. News tone is carried by the GDELT series above.
]

# Maps overall_confidence_index onto the POSITIVE/NEUTRAL/NEGATIVE vocabulary
# the decision prompt already uses for news sentiment. Cut points are the
# 33rd/67th percentiles over the TRAINING window only, then applied unchanged
# to every day. Computing them over the whole build window would let each
# evaluation day's label depend on index values the agent has not reached yet.
# They are recorded in the run log so the mapping is reproducible.
SENTIMENT_LEVELS = ("NEGATIVE", "NEUTRAL", "POSITIVE")

TITLE = "Consumer behavioural indicators (alternative-data panel)"

PREAMBLE = (
    "The following consumer-behaviour indicators are derived from music "
    "streaming characteristics, Google search interest, and news tone. They "
    "describe the public mood as of this date and are not derived from any "
    "market price. They are provided as background on consumer sentiment; "
    "weigh them as you would any other non-price information."
)


def _sentiment_for(series: pd.Series, calibration: pd.Series) -> pd.Series:
    """Bucket the confidence index into the prompt's sentiment vocabulary,
    with cut points taken from `calibration` (the training window) alone."""
    lo, hi = calibration.quantile(0.33), calibration.quantile(0.67)
    log.info("Sentiment cut points (from %d training days): "
             "NEGATIVE < %.4f <= NEUTRAL <= %.4f < POSITIVE",
             calibration.notna().sum(), lo, hi)
    return pd.Series(
        pd.cut(series, [-float("inf"), lo, hi, float("inf")], labels=SENTIMENT_LEVELS),
        index=series.index,
    ).astype(str)


def _verbalise(row: pd.Series, thesis: str | None = None) -> str:
    """Render one day's bundle as the prose block the prompt will receive."""
    lines = [PREAMBLE, ""] + ([thesis, ""] if thesis else [])
    for column, label, fmt in BUNDLE:
        value = row[column]
        rendered = "unavailable" if pd.isna(value) else fmt.format(value)
        lines.append(f"- {label}: {rendered}")
    return "\n".join(lines)


def config_literals(config: Path) -> dict:
    """Read the top-level literal assignments (dates, asset, costs...) from an
    experiment config without running it. A plain reference to an earlier
    name (`look_back_days = long_term_past_date_range`) is followed; other
    non-literal values are skipped."""
    values = {}
    for node in ast.parse(config.read_text()).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            if isinstance(node.value, ast.Name) and node.value.id in values:
                values[node.targets[0].id] = values[node.value.id]
                continue
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return values


def build(asset: str, start: str, end: str, calib_end: str,
          min_coverage: float = 0.95) -> pd.DataFrame:
    """Rows from `start` to `end`; sentiment cut points from `start` to `calib_end`."""
    check_frozen()
    log.info("Feature matrix: frozen snapshot %s (sha256 %s...)",
             FROZEN_MATRIX_COMMIT, FROZEN_MATRIX_SHA256[:12])
    columns = ["date"] + [c for c, _, _ in BUNDLE]
    frame = pd.read_csv(FEATURE_MATRIX, usecols=columns, parse_dates=["date"])
    frame = frame[(frame["date"] >= start) & (frame["date"] <= end)]
    frame = frame.sort_values("date").reset_index(drop=True)

    if frame.empty:
        raise SystemExit(f"No feature rows between {start} and {end}.")

    # Report per-feature coverage BEFORE assembling: a feature that is mostly
    # null still produces a valid row (rendered "unavailable"), which would hide
    # the gap inside prose rather than surfacing it.
    log.info("Feature coverage over %d days (%s to %s):",
             len(frame), frame["date"].min().date(), frame["date"].max().date())
    for column, label, _ in BUNDLE:
        share = frame[column].notna().mean()
        flag = "" if share >= min_coverage else "   <-- BELOW THRESHOLD"
        log.info("  %-34s %5.1f%%%s", column, 100 * share, flag)

    out = pd.DataFrame({
        "timestamp": frame["date"],
        "sentiment": _sentiment_for(
            frame["overall_confidence_index"],
            frame.loc[frame["date"] <= calib_end, "overall_confidence_index"],
        ),
        "title": TITLE,
        "text": frame.apply(_verbalise, axis=1),
    })

    for name, rows in (("training", out["timestamp"] <= calib_end),
                       ("after training", out["timestamp"] > calib_end)):
        shares = out.loc[rows, "sentiment"].value_counts(normalize=True)
        log.info("Sentiment mix, %s: %s", name, ", ".join(
            f"{level} {100 * shares.get(level, 0):.0f}%" for level in SENTIMENT_LEVELS))

    # Mirror the loader's own filter so the count we report is the count the
    # agent will actually see.
    survivors = out.dropna(axis=0, how="any")
    dropped = len(out) - len(survivors)
    if dropped:
        log.warning(
            "%d of %d rows carry a null in a required column and will be "
            "DROPPED by finagent's loader — those days silently fall back to "
            "the control condition.", dropped, len(out),
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{asset}.parquet"
    survivors.to_parquet(path, index=False)
    log.info("Wrote %s (%d guidance days)", path, len(survivors))

    thesis = THESIS_TEXT.read_text().strip()
    with_thesis = survivors.assign(text=frame.loc[survivors.index].apply(_verbalise, axis=1, thesis=thesis))
    THESIS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with_thesis.to_parquet(THESIS_OUTPUT_DIR / f"{asset}.parquet", index=False)
    log.info("Wrote %s (thesis text sha256 %s...)", THESIS_OUTPUT_DIR / f"{asset}.parquet", thesis_sha256()[:12])
    return survivors


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", default="SPY")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="experiment config to take the dates from")
    args = parser.parse_args()
    dates = config_literals(args.config)
    frame = build(args.asset, dates["train_start_date"], dates["valid_end_date"],
                  calib_end=dates["train_end_date"])
    print("\n--- sample row as the prompt will render it ---")
    row = frame.iloc[len(frame) // 2]
    print(f"Headline: {row['title']}\nContent: {row['text']}\nSentiment: {row['sentiment']}")


if __name__ == "__main__":
    main()
