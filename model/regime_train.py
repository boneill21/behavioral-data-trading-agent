"""
Regime Train: Discover Consumer-Confidence Regimes, Train a Classifier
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

Two-stage training pipeline:
  1. UNSUPERVISED: KMeans clusters weekly mood-signal history
     (model/regime_features.py's CLUSTER_COLUMNS) into K regimes —
     "regimes" meaning groupings of weeks with similar consumer
     confidence/certainty-of-the-future signal, not anything
     Spotify-chart-related (see regime_features.py's docstring on
     why chart columns are excluded). K is chosen automatically via
     silhouette score over K_RANGE, but nothing forces a "final"
     interpretation — this script prints each cluster's mean profile
     specifically so a human can look at the numbers and assign each
     one a name/meaning ("Anxious/Contracting", "Confident/Expansive",
     etc.), per this project's "regimes we can later define" framing.
  2. SUPERVISED: an XGBoost multi-class classifier is trained to
     predict a week's KMeans cluster label from
     model/regime_features.py's CLASSIFIER_COLUMNS (a superset of the
     clustering columns — includes gdelt_avg_tone/gdelt_volume_pct,
     which XGBoost can use natively despite real missing data, unlike
     KMeans). This is what makes regime_predict.py's "place the
     current state of the world into a regime" usable: KMeans has no
     way to score a brand-new row without being refit on the whole
     history, but a trained classifier can score one row instantly
     and is exactly what you want for repeated inference on live
     data going forward.

READ THIS FIRST:
  - K_RANGE / K selection: tries every K in K_RANGE, scores each via
    mean silhouette score (higher = better-separated clusters), picks
    the best. With ~160 weeks of real history (2023-05+) and mood
    signals this is a small, low-stakes model — not a place to expect
    razor-sharp cluster separation. Re-running as more weeks
    accumulate may shift which K silhouette prefers; that's expected,
    not a bug.
  - TRAIN/TEST SPLIT IS TIME-ORDERED, NOT RANDOM — the last
    TEST_FRACTION of weeks (chronologically) are held out for the
    classifier's accuracy check. A random split would let the
    classifier "see" weeks from both sides of an autocorrelated
    regime and overstate how well it generalizes to genuinely new,
    future weeks — the actual use case in regime_predict.py.
  - The classifier's job is ONLY to reproduce KMeans's own labels
    fast — its accuracy ceiling is bounded by how cleanly KMeans
    separated the regimes in the first place, not by some external
    ground truth (there isn't one; "regime" is a construct this
    pipeline defines, not an observed label).

Output (to model/artifacts/):
  - scaler.joblib          StandardScaler fit on CLUSTER_COLUMNS
  - kmeans.joblib           the fitted KMeans model
  - classifier.json         the fitted XGBoost classifier (native format)
  - regime_profiles.csv     each regime's mean value per CLUSTER_COLUMNS
                             column, plus its week count — read this to
                             decide what to call each regime
  - feature_columns.json    {"cluster": [...], "classifier": [...]} —
                             the exact columns/order both models expect

Setup:
    pip install pandas scikit-learn xgboost joblib   (already dependencies)
    Run features/build_feature_matrix.py first.

    Run standalone (from the repo root): python -m model.regime_train
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .regime_features import CLASSIFIER_COLUMNS, CLUSTER_COLUMNS, load_weekly_mood_matrix

log = logging.getLogger(__name__)

ARTIFACTS_DIR = Path("model") / "artifacts"
K_RANGE = range(3, 7)
TEST_FRACTION = 0.2
RANDOM_STATE = 42


def fit_best_kmeans(X_scaled: pd.DataFrame) -> tuple[KMeans, int, float]:
    """Fits KMeans for every K in K_RANGE, returns the one with the
    best mean silhouette score."""
    best_model, best_k, best_score = None, None, -1.0
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        log.info("K=%d: silhouette=%.4f", k, score)
        if score > best_score:
            best_model, best_k, best_score = km, k, score
    return best_model, best_k, best_score


def build_regime_profiles(weekly: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    profiles = weekly[CLUSTER_COLUMNS].groupby(labels).mean()
    profiles["week_count"] = weekly.groupby(labels).size()
    profiles.index.name = "regime"
    return profiles.round(3)


def train_classifier(
    X: pd.DataFrame, y: pd.Series
) -> tuple[XGBClassifier, float]:
    """Time-ordered train/test split (see module docstring) —
    trains on the earlier (1 - TEST_FRACTION) of weeks, evaluates on
    the most recent TEST_FRACTION."""
    split_idx = int(len(X) * (1 - TEST_FRACTION))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    clf = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        objective="multi:softprob",
        random_state=RANDOM_STATE,
    )
    clf.fit(X_train, y_train)

    test_accuracy = float("nan")
    if len(X_test) > 0:
        preds = clf.predict(X_test)
        test_accuracy = accuracy_score(y_test, preds)
        log.info(
            "Holdout accuracy on last %d weeks (%s to %s): %.3f",
            len(X_test),
            X_test.index.min().date(),
            X_test.index.max().date(),
            test_accuracy,
        )

    # Refit on the FULL history for the saved/deployed model — the
    # held-out split above is only for measuring generalization, not
    # for producing the artifact regime_predict.py actually uses.
    clf.fit(X, y)
    return clf, test_accuracy


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    weekly = load_weekly_mood_matrix()
    weekly[CLUSTER_COLUMNS] = weekly[CLUSTER_COLUMNS].fillna(weekly[CLUSTER_COLUMNS].median())
    log.info("Loaded %d weekly rows (%s to %s)", len(weekly), weekly.index.min().date(), weekly.index.max().date())

    scaler = StandardScaler()
    X_cluster_scaled = pd.DataFrame(
        scaler.fit_transform(weekly[CLUSTER_COLUMNS]),
        index=weekly.index,
        columns=CLUSTER_COLUMNS,
    )

    kmeans, best_k, best_score = fit_best_kmeans(X_cluster_scaled)
    log.info("Selected K=%d (silhouette=%.4f)", best_k, best_score)
    labels = pd.Series(kmeans.labels_, index=weekly.index, name="regime")

    profiles = build_regime_profiles(weekly, labels)
    print("\nRegime profiles (mean z-scored value per column, by regime):\n")
    print(profiles.to_string())

    # XGBoost gets CLASSIFIER_COLUMNS (superset, with real NaN in
    # gdelt_* left as-is — it handles missing values natively).
    X_classifier = weekly[CLASSIFIER_COLUMNS]
    classifier, test_accuracy = train_classifier(X_classifier, labels)

    joblib.dump(scaler, ARTIFACTS_DIR / "scaler.joblib")
    joblib.dump(kmeans, ARTIFACTS_DIR / "kmeans.joblib")
    classifier.save_model(ARTIFACTS_DIR / "classifier.json")
    profiles.to_csv(ARTIFACTS_DIR / "regime_profiles.csv")
    with open(ARTIFACTS_DIR / "feature_columns.json", "w") as f:
        json.dump({"cluster": CLUSTER_COLUMNS, "classifier": CLASSIFIER_COLUMNS}, f, indent=2)

    log.info(
        "Saved model artifacts to %s (K=%d, holdout accuracy=%.3f)",
        ARTIFACTS_DIR,
        best_k,
        test_accuracy,
    )


if __name__ == "__main__":
    main()
