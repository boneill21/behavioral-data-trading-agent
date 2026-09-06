"""
Regime Predict: Score a Week Into a Predicted Next-Week Regime
------------------------------------------------------------------

Inference-only. Loads the artifacts regime_train.py saved and scores one
week's alternative-data features into a predicted regime for the
FOLLOWING week.

>>> READ THIS FIRST — WHAT THE OUTPUT MEANS (AND CURRENTLY DOESN'T) <<<
  A prediction here is a claim about the week AFTER the week you pass
  in, because that is how labels/build_regime_labels.py defines the
  target.

  AS OF 2026-08-13 THIS MODEL HAS NO DEMONSTRATED PREDICTIVE VALUE.
  On the held-out period its macro-F1 (0.206) is indistinguishable from
  random guessing that respects class frequencies (0.206) and from
  simply repeating last week's regime (0.202), and its raw accuracy
  (26%) is BELOW the 39% you get by always predicting `baseline`.
  Read model/artifacts/metrics.json before using any output from here
  for anything. Treat the class probabilities as a diagnostic of what
  the model has learned, not as a forecast to act on.

  This is reported rather than hidden because the previous version of
  this pipeline produced near-perfect accuracy against its own KMeans
  labels and that number meant nothing. An honest low score against
  real labels is more useful than a high score against invented ones.

READ THIS FIRST (mechanics):
  - COLUMNS COME FROM THE ARTIFACT, NOT FROM THIS FILE. Feature
    selection depends on measured coverage and changes as data
    accumulates, so regime_train.py records the exact list and order it
    used; this module replays it. A column missing from the current
    matrix is passed as NaN rather than skipped, because dropping it
    would shift every later column by one position and produce
    confident nonsense.
  - NaN IS EXPECTED AND FINE. XGBoost learned a default direction for
    missing values at train time, so a week where (say) the Spotify
    chart aggregates are absent still scores.

Usage:
    python -m model.regime_predict                       # most recent week
    python -m model.regime_predict --week-ending 2026-03-15
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from .regime_features import load_weekly_features

log = logging.getLogger(__name__)

ARTIFACTS_DIR = Path("model") / "artifacts"


def load_artifacts() -> tuple[XGBClassifier, list[str], list[str]]:
    classifier_path = ARTIFACTS_DIR / "classifier.json"
    if not classifier_path.exists():
        raise SystemExit(
            f"{classifier_path} not found — run `python -m model.regime_train` first."
        )
    model = XGBClassifier()
    model.load_model(classifier_path)
    columns = json.loads((ARTIFACTS_DIR / "feature_columns.json").read_text())
    classes = json.loads((ARTIFACTS_DIR / "label_classes.json").read_text())
    return model, columns, classes


def feature_row(week_ending: str | None, columns: list[str]) -> tuple[pd.Series, pd.Timestamp]:
    weekly = load_weekly_features()
    if week_ending:
        target = pd.Timestamp(week_ending)
        if target not in weekly.index:
            nearest = weekly.index[weekly.index.get_indexer([target], method="nearest")[0]]
            log.warning("No row for %s — using nearest available week %s",
                        target.date(), nearest.date())
            target = nearest
    else:
        target = weekly.index.max()

    # Missing columns are added as NaN to preserve order — see docstring.
    for column in columns:
        if column not in weekly.columns:
            log.warning("Column %r absent from the matrix — passing NaN", column)
            weekly[column] = pd.NA
    return weekly.loc[target, columns], target


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(
        description="Predict the regime of the week FOLLOWING the given week.")
    parser.add_argument("--week-ending", default=None, help="YYYY-MM-DD")
    args = parser.parse_args()

    model, columns, classes = load_artifacts()
    row, week = feature_row(args.week_ending, columns)

    frame = row.to_frame().T.astype(float)
    probabilities = model.predict_proba(frame)[0]
    ranked = pd.Series(probabilities, index=classes).sort_values(ascending=False)

    missing = int(row.isna().sum())
    print(f"\nFeatures from week ending {week.date()} "
          f"({len(columns) - missing}/{len(columns)} present)")
    print(f"Prediction is for the week AFTER that: {(week + pd.Timedelta(days=7)).date()}\n")
    for name, probability in ranked.items():
        marker = " <-- predicted" if name == ranked.index[0] else ""
        print(f"  {name:<26}{probability:6.1%}{marker}")

    metrics_path = ARTIFACTS_DIR / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        if not metrics.get("beats_persistence", False):
            print("\n  WARNING: this model does not beat a persistence baseline on "
                  "held-out data (see metrics.json). The ranking above should not "
                  "be treated as a forecast.")


if __name__ == "__main__":
    main()
