"""
Build Regime Labels: The Final Ground Truth
------------------------------------------------

Joins the two label axes, applies THE forward shift, and cuts the
resulting scores into the regime taxonomy that model/ is trained to
predict.

The 2x2 (plus baseline) follows Peter Atwater's "The Confidence Map"
framing, in which consumer confidence is read on two independent axes
— CERTAINTY (how predictable the future feels) and CONTROL (how much
agency people feel over outcomes) — rather than as a single scalar:

                      | HIGH control          | LOW control
    ------------------+-----------------------+------------------------
    HIGH confidence   | confident_            | complacent_
                      |   differentiated      |   herding
                      | steady advance with   | steady advance, but
                      | real dispersion —     | everything moving as
                      | selection pays        | one narrative trade
    ------------------+-----------------------+------------------------
    LOW confidence    | anxious_active        | panic_crisis
                      | no clear direction,   | flight to safety with
                      | heavy rotation —      | correlations at ~1 —
                      | a trader's market     | indiscriminate selling

    anything else     | baseline

>>> READ THIS FIRST — THE FORWARD SHIFT LIVES HERE, AND ONLY HERE <<<
  A row with week_ending = t carries a label built from market
  behaviour over the week AFTER t. The features joined to that row (on
  the alternative-data side) are observable AS OF t. That one-week
  offset is the entire predictive claim of this project: the model is
  asked to predict a market regime that has not happened yet from
  consumer/alternative signals that already have.

  Both axis modules deliberately emit CONTEMPORANEOUS scores — indexed
  by the week they describe — so that the shift is applied exactly
  once, in this file. If a future change applies it in an axis module
  too, the label silently becomes a two-week-ahead forecast and every
  accuracy number becomes meaningless while still looking plausible.
  `label_week_ending` is written into the output specifically so this
  is auditable rather than trusted.

READ THIS FIRST (thresholds):
  - THRESHOLDS ARE EX-POST (FULL-SAMPLE QUANTILES), DELIBERATELY, AND
    THIS IS THE ONE PLACE THAT IS TRUE. Regimes here are a descriptive
    taxonomy defined over the study period — the model is trained once
    on history and then applied to new weeks — so defining the
    taxonomy with knowledge of the whole sample is a labelling choice,
    not leakage. Nothing on the FEATURE side ever sees future data,
    and the z-scoring inside control_axis.py remains strictly
    point-in-time. Stated plainly so a reader can check it rather than
    wonder: a regime boundary drawn at the 40th percentile of the full
    history could not have been known in real time; the features used
    to predict which side of it a week falls on could.
  - 40/60 RATHER THAN TERCILES. A week is "high" above the 60th
    percentile and "low" below the 40th, so 80% of weeks are in an
    outer bin on any one axis and ~64% land in a quadrant. Terciles
    (33/67) were considered and rejected: at this project's usable
    history (~170 weeks of overlapping alternative data) they would
    leave too few weeks per quadrant to train on. The cost is that
    "high" and "low" are nearer the middle of the distribution than a
    tercile split would make them — the classes are wider and
    correspondingly less extreme.
  - BASELINE MEANS "NEITHER AXIS WAS DECISIVE", i.e. at least one axis
    sat in its middle 40-60 band. It does NOT mean "we could not
    compute a score": weeks lacking a score (warm-up, missing rungs,
    or the final week with no following week to score) are NaN and are
    EXCLUDED, never folded into baseline. Baseline is a real class the
    model must predict; polluting it with un-computable weeks would
    give the majority class two unrelated meanings.
    (An earlier design defined baseline as "the two control proxies
    disagreed" — that construction died with the removal of ^SKEW from
    the control axis; see control_axis.py.)
  - PARTIAL WEEKS ARE KEPT AND FLAGGED, NOT DROPPED — `label_trading_days`
    reports how many equity sessions the labelled week actually
    contained, so holiday weeks and the in-progress current week can
    be filtered downstream without recomputing anything here.

Output: data/regime_labels_weekly.csv
    week_ending, regime, confidence_score, control_score,
    confidence_bucket, control_bucket, label_week_ending,
    label_trading_days

Setup:
    Run `python -m dataCollection.utility.market_source` first.
    Run standalone (from "Data Pipelining/"): python -m labels.build_regime_labels
    (runs both axis modules internally — no need to run them separately)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .confidence_axis import build_confidence_axis
from .control_axis import build_control_axis
from .paths import DATA_DIR

log = logging.getLogger(__name__)

OUTPUT_PATH = DATA_DIR / "regime_labels_weekly.csv"

LOW_QUANTILE = 0.40
HIGH_QUANTILE = 0.60

REGIME_NAMES = {
    ("high", "high"): "confident_differentiated",
    ("high", "low"): "complacent_herding",
    ("low", "high"): "anxious_active",
    ("low", "low"): "panic_crisis",
}
BASELINE = "baseline"


def _bucket(series: pd.Series) -> pd.Series:
    """Ex-post 40/60 quantile buckets — see module docstring."""
    low, high = series.quantile(LOW_QUANTILE), series.quantile(HIGH_QUANTILE)
    return pd.Series(
        np.select(
            [series < low, series > high],
            ["low", "high"],
            default="mid",
        ),
        index=series.index,
    ).where(series.notna())


def build_regime_labels() -> pd.DataFrame:
    confidence = build_confidence_axis()
    control = build_control_axis()

    # Reindex both onto one contiguous weekly grid BEFORE shifting —
    # shift(-1) is positional, so a missing week would silently make
    # the shift skip two calendar weeks for the rows around it.
    weeks = pd.date_range(
        min(confidence.index.min(), control.index.min()),
        max(confidence.index.max(), control.index.max()),
        freq="W",
        name="week_ending",
    )
    confidence = confidence.reindex(weeks)
    control = control.reindex(weeks)

    frame = pd.DataFrame(index=weeks)
    # THE forward shift — the label for week t describes week t+1.
    frame["confidence_score"] = confidence["confidence_score"].shift(-1)
    frame["control_score"] = control["control_score"].shift(-1)
    frame["label_week_ending"] = pd.Series(weeks, index=weeks).shift(-1)
    frame["label_trading_days"] = confidence["trading_days"].shift(-1)

    scored = frame["confidence_score"].notna() & frame["control_score"].notna()
    frame["confidence_bucket"] = _bucket(frame["confidence_score"].where(scored))
    frame["control_bucket"] = _bucket(frame["control_score"].where(scored))

    pairs = list(zip(frame["confidence_bucket"], frame["control_bucket"]))
    frame["regime"] = [REGIME_NAMES.get(p, BASELINE) for p in pairs]
    frame.loc[~scored, "regime"] = np.nan

    frame = frame[scored]
    log.info(
        "Regime labels: %d labelled weeks (%s to %s)",
        len(frame), frame.index.min().date(), frame.index.max().date(),
    )
    frame = frame[
        [
            "regime", "confidence_score", "control_score",
            "confidence_bucket", "control_bucket",
            "label_week_ending", "label_trading_days",
        ]
    ]
    # Round only the float columns — .round() on the whole frame warns
    # (and no-ops) on the datetime label_week_ending column.
    numeric = ["confidence_score", "control_score"]
    frame[numeric] = frame[numeric].round(6)
    return frame


def _report(frame: pd.DataFrame, title: str):
    print(f"\n=== {title} (n={len(frame)}) ===")
    if frame.empty:
        print("  (no rows)")
        return
    counts = frame["regime"].value_counts()
    for name, count in counts.items():
        print(f"  {name:<26} {count:5d}  {100 * count / len(frame):5.1f}%")


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    frame = build_regime_labels()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_PATH)
    log.info("Saved %s", OUTPUT_PATH)

    _report(frame, "Full label history")
    # The window that actually matters: where alternative-data
    # features exist to pair with these labels.
    _report(frame[frame.index >= "2023-05-01"], "Overlap with alternative data (2023-05+)")


if __name__ == "__main__":
    main()
