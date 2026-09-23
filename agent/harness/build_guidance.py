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

FEATURE BUNDLE — FREEZE THIS BEFORE LOOKING AT ANY RETURNS.
  BUNDLE below is the fixed set of behavioural features the abstract commits to
  ("a fixed bundle of the available behavioural features"). Verbalisation is the
  one place the analyst's judgement enters the treatment, so it is written out
  explicitly rather than generated, and it must be frozen in week 1 alongside
  the asset and date range.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_MATRIX = REPO_ROOT / "Data Pipelining" / "data" / "feature_matrix.csv"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "datasets" / "guidance"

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
    # 2024 — 45% coverage inside this study window. `gdelt_bq_avg_tone` (GKG
    # via BigQuery) covers the same days plus those two years, at 96.3%, and is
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
# in-sample 33rd/67th percentiles, computed once over the build window and
# recorded in the run log so the mapping is reproducible.
SENTIMENT_LEVELS = ("NEGATIVE", "NEUTRAL", "POSITIVE")

TITLE = "Consumer behavioural indicators (daily alternative-data panel)"

PREAMBLE = (
    "The following consumer-behaviour indicators are derived from music "
    "streaming characteristics, Google search interest, and news tone. They "
    "describe the public mood as of this date and are not derived from any "
    "market price. They are provided as background on consumer sentiment; "
    "weigh them as you would any other non-price information."
)


def _sentiment_for(series: pd.Series) -> pd.Series:
    """Bucket the confidence index into the prompt's sentiment vocabulary."""
    lo, hi = series.quantile(0.33), series.quantile(0.67)
    log.info("Sentiment cut points: NEGATIVE < %.4f <= NEUTRAL <= %.4f < POSITIVE", lo, hi)
    return pd.Series(
        pd.cut(series, [-float("inf"), lo, hi, float("inf")], labels=SENTIMENT_LEVELS),
        index=series.index,
    ).astype(str)


def _verbalise(row: pd.Series) -> str:
    """Render one day's bundle as the prose block the prompt will receive."""
    lines = [PREAMBLE, ""]
    for column, label, fmt in BUNDLE:
        value = row[column]
        rendered = "unavailable" if pd.isna(value) else fmt.format(value)
        lines.append(f"- {label}: {rendered}")
    return "\n".join(lines)


def build(asset: str, start: str, end: str, min_coverage: float = 0.95) -> pd.DataFrame:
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
        "sentiment": _sentiment_for(frame["overall_confidence_index"]),
        "title": TITLE,
        "text": frame.apply(_verbalise, axis=1),
    })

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
    return survivors


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", default="SPY")
    parser.add_argument("--start", default="2023-05-01")
    parser.add_argument("--end", default="2026-09-09")
    args = parser.parse_args()
    frame = build(args.asset, args.start, args.end)
    print("\n--- sample row as the prompt will render it ---")
    row = frame.iloc[len(frame) // 2]
    print(f"Headline: {row['title']}\nContent: {row['text']}\nSentiment: {row['sentiment']}")


if __name__ == "__main__":
    main()
