"""
Regime Predict: Classify Current (or Any) Week Into a Trained Regime
--------------------------------------------------------------------------

>>> SUPERSEDED — THIS MODULE HAS NOT BEEN MIGRATED YET <<<
  Everything below describes the project's ORIGINAL unsupervised
  design: KMeans clusters weekly mood signals into regimes, and an
  XGBoost classifier is trained to reproduce those cluster labels.
  The project has since moved to a supervised design in which the
  ground truth is the REALIZED ASSET-PRICE regime of the following
  week (see labels/ — labels/build_regime_labels.py produces
  data/regime_labels_weekly.csv).

  This module still reads only data/feature_matrix.csv and has no
  knowledge of the label file. It runs, but it answers the old
  question. The rewrite drops KMeans/silhouette entirely and trains
  directly against the realized-price labels; until then, treat any
  output from here as legacy.

Inference-only — loads the artifacts regime_train.py saved and scores
one week's mood-signal row with the trained XGBoost classifier (NOT
KMeans directly — KMeans has no way to place a brand-new point without
the full history it was fit on; the classifier is what makes "run
inference on current data" actually fast/practical, see
regime_train.py's docstring).

READ THIS FIRST:
  - Defaults to the MOST RECENT week in data/feature_matrix.csv
    ("the current state of the world") — pass --week-ending to score
    any historical week instead (useful for sanity-checking against
    regime_profiles.csv, or spot-checking a specific past event).
  - Prints the predicted regime id, its probability, and the full
    probability distribution across all regimes — a low-confidence
    top prediction (probabilities spread fairly evenly) is itself
    informative ("the current week doesn't clearly resemble any one
    historical regime yet") and worth reporting, not hiding behind a
    single hard label.
  - Regime IDs are just the integers KMeans assigned (0, 1, 2, ...) —
    this script does NOT guess a human name for them. Read
    model/artifacts/regime_profiles.csv (each regime's mean signal
    values) to decide what each one represents, per this project's
    "regimes we can later define" framing, and update REGIME_LABELS
    below once you have names you're confident in.

Setup:
    pip install pandas xgboost joblib   (already dependencies)
    Run model/regime_train.py first — this script only loads its output.

    Run standalone (from the repo root):
        python -m model.regime_predict
        python -m model.regime_predict --week-ending 2024-03-10
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBClassifier

from .regime_features import load_weekly_mood_matrix

log = logging.getLogger(__name__)

ARTIFACTS_DIR = Path("model") / "artifacts"

# Fill in once regime_profiles.csv has been reviewed and each regime
# id has a real interpretation — left blank (id-only) until then.
REGIME_LABELS: dict[int, str] = {}


def load_artifacts():
    with open(ARTIFACTS_DIR / "feature_columns.json") as f:
        columns = json.load(f)
    classifier = XGBClassifier()
    classifier.load_model(ARTIFACTS_DIR / "classifier.json")
    return classifier, columns["classifier"]


def predict_week(week_ending: str | None = None) -> tuple[pd.Timestamp, int, dict[int, float]]:
    classifier, classifier_columns = load_artifacts()
    weekly = load_weekly_mood_matrix()

    if week_ending is not None:
        target = pd.Timestamp(week_ending)
        if target not in weekly.index:
            available = weekly.index.max()
            raise ValueError(
                f"No week ending exactly on {target.date()} in feature_matrix.csv "
                f"(latest available: {available.date()}). Weeks are indexed by "
                f"the ISO week's last date — check data/feature_matrix.csv."
            )
        row = weekly.loc[[target]]
    else:
        row = weekly.iloc[[-1]]

    X = row[classifier_columns]
    proba = classifier.predict_proba(X)[0]
    predicted = int(proba.argmax())
    proba_by_regime = {i: round(float(p), 4) for i, p in enumerate(proba)}
    return row.index[0], predicted, proba_by_regime


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--week-ending",
        default=None,
        help="YYYY-MM-DD, must match an exact week_ending date in feature_matrix.csv. "
        "Defaults to the most recent available week.",
    )
    args = parser.parse_args()

    week_ending, predicted, proba_by_regime = predict_week(args.week_ending)
    label = REGIME_LABELS.get(predicted, f"regime {predicted}")

    print(f"\nWeek ending {week_ending.date()}:")
    print(f"  Predicted: {label} (confidence {proba_by_regime[predicted]:.1%})")
    print("  Full distribution:")
    for regime_id, p in sorted(proba_by_regime.items(), key=lambda kv: -kv[1]):
        name = REGIME_LABELS.get(regime_id, f"regime {regime_id}")
        print(f"    {name}: {p:.1%}")


if __name__ == "__main__":
    main()
