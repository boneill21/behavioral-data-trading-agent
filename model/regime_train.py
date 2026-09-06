"""
Regime Train: Predict Next Week's Market Regime From Alternative Data
------------------------------------------------------------------------------

Trains an XGBoost multi-class classifier to predict the regime label of
the FOLLOWING week from this week's alternative-data features.

Features: data/feature_matrix.csv (consumer mood proxies, news tone,
Spotify chart aggregates) — see model/regime_features.py.
Labels:   data/regime_labels_weekly.csv, derived in labels/ from the
realized behaviour of a fixed risk ladder and sector dispersion.

WHAT CHANGED FROM v1: the old version discovered regimes with KMeans and
then trained a classifier to reproduce its own cluster labels. Its
"near-perfect holdout accuracy" measured only how learnable KMeans's
own partition was — there was no external ground truth, so the number
could not say anything about markets. This version trains against real
realized-price labels, which means accuracy is now a claim that can
actually be wrong. Expect much lower numbers, and treat that as the
metric becoming honest rather than the model getting worse.

>>> READ THIS FIRST — HOW TO TELL IF THIS MODEL IS WORTH ANYTHING <<<
  Raw accuracy is close to meaningless here. `baseline` is ~37% of
  weeks, so a model that always predicts it scores 37% while knowing
  nothing. Worse, regimes are strongly autocorrelated: simply repeating
  LAST week's regime is a genuinely hard benchmark that uses no
  features at all.

  This script therefore always reports three reference points
  alongside the model:
    - majority     : always predict the most common class
    - stratified   : random guessing that respects class frequencies
    - persistence  : predict last week's actual regime
  A model that does not clearly beat PERSISTENCE on macro-F1 has not
  demonstrated that alternative data carries usable signal, whatever
  its accuracy says.

  MACRO-F1 IS THE HEADLINE METRIC, not accuracy: it weights all five
  regimes equally, so a model that quietly ignores the rarer, more
  interesting regimes (panic_crisis, complacent_herding) cannot hide
  behind the majority class.

READ THIS FIRST (the rest):
  - THE SPLIT IS TIME-ORDERED, NEVER RANDOM. The last TEST_FRACTION of
    weeks, chronologically, are held out. A random split would put
    weeks from both sides of an autocorrelated regime in train and
    test, letting the model interpolate within an episode it has
    already seen and reporting a generalisation number that would not
    survive contact with a genuinely future week.
  - CLASS WEIGHTS ARE APPLIED, because the classes are imbalanced
    (~37% baseline vs ~14% complacent_herding) and the rare regimes are
    the ones worth predicting. Weights are computed on the TRAIN split
    only — deriving them from the full sample would leak the test
    period's class balance into training.
  - LAGGED LABELS ARE NOT USED AS FEATURES, deliberately. Feeding the
    model last week's realized regime would improve accuracy and would
    be legitimate in deployment, but it would change the question from
    "does alternative data predict market regimes" to "does it add
    anything on top of autocorrelation". Persistence is reported as a
    baseline instead, which answers that second question honestly
    without contaminating the first.
  - THE MODEL SAVED FOR INFERENCE IS REFIT ON ALL WEEKS. The held-out
    split exists to measure generalisation; once measured, throwing
    away the most recent (most relevant) weeks would make the deployed
    model worse for no benefit.

Output (model/artifacts/):
  classifier.json        the fitted XGBoost model
  feature_columns.json   exact columns/order used — regime_predict.py
                          reads this so inference cannot drift
  label_classes.json     class index -> regime name
  metrics.json           holdout metrics and baseline comparisons

Setup:
    Run features/build_feature_matrix.py and labels/build_regime_labels.py
    first, then: python -m model.regime_train
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from xgboost import XGBClassifier

from .regime_features import load_training_data

log = logging.getLogger(__name__)

ARTIFACTS_DIR = Path("model") / "artifacts"
TEST_FRACTION = 0.2
RANDOM_STATE = 42


def time_ordered_split(X: pd.DataFrame, y: pd.Series):
    split = int(len(X) * (1 - TEST_FRACTION))
    return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]


def class_weights(y_train: pd.Series) -> dict:
    """Inverse-frequency weights from the TRAIN split only."""
    counts = y_train.value_counts()
    total = len(y_train)
    return {label: total / (len(counts) * count) for label, count in counts.items()}


def baseline_predictions(y_train: pd.Series, y_test: pd.Series) -> dict[str, np.ndarray]:
    """The three reference points every run is judged against."""
    rng = np.random.default_rng(RANDOM_STATE)
    majority = y_train.value_counts().idxmax()

    # persistence = last week's ACTUAL regime. The first test week uses
    # the final training week, so no future information is used.
    previous = pd.concat([y_train.iloc[[-1]], y_test.iloc[:-1]])
    return {
        "majority": np.full(len(y_test), majority),
        "stratified": rng.choice(
            y_train.value_counts().index,
            size=len(y_test),
            p=(y_train.value_counts() / len(y_train)).values,
        ),
        "persistence": previous.values,
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_training_data()
    X_train, X_test, y_train, y_test = time_ordered_split(X, y)
    log.info(
        "Train %d weeks (%s..%s) | Test %d weeks (%s..%s)",
        len(X_train), X_train.index.min().date(), X_train.index.max().date(),
        len(X_test), X_test.index.min().date(), X_test.index.max().date(),
    )

    classes = sorted(y.unique())
    to_int = {name: i for i, name in enumerate(classes)}
    weights = class_weights(y_train)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=len(classes),
        random_state=RANDOM_STATE,
        eval_metric="mlogloss",
    )
    model.fit(
        X_train, y_train.map(to_int),
        sample_weight=y_train.map(weights).values,
    )

    predicted = pd.Series(model.predict(X_test), index=y_test.index).map(
        {i: name for name, i in to_int.items()}
    )

    model_f1 = f1_score(y_test, predicted, average="macro", zero_division=0)
    model_acc = float((predicted == y_test).mean())

    print("\n=== Holdout performance (last %d weeks) ===" % len(y_test))
    print(classification_report(y_test, predicted, zero_division=0))
    print("Confusion matrix (rows = actual, cols = predicted):")
    print(pd.DataFrame(
        confusion_matrix(y_test, predicted, labels=classes),
        index=[f"actual_{c}" for c in classes], columns=classes,
    ).to_string())

    print("\n=== Model vs. baselines (macro-F1 is the one that matters) ===")
    rows = [{"method": "MODEL", "macro_f1": model_f1, "accuracy": model_acc}]
    for name, preds in baseline_predictions(y_train, y_test).items():
        rows.append({
            "method": name,
            "macro_f1": f1_score(y_test, preds, average="macro", zero_division=0),
            "accuracy": float((preds == y_test.values).mean()),
        })
    comparison = pd.DataFrame(rows).set_index("method").round(4)
    print(comparison.to_string())

    persistence_f1 = comparison.loc["persistence", "macro_f1"]
    if model_f1 <= persistence_f1:
        log.warning(
            "Model macro-F1 (%.3f) does NOT beat persistence (%.3f) — on this "
            "evidence the alternative data is not adding usable signal beyond "
            "the fact that regimes persist. Do not read the accuracy figure as "
            "success.", model_f1, persistence_f1,
        )
    else:
        log.info("Model beats persistence on macro-F1 (%.3f vs %.3f)",
                 model_f1, persistence_f1)

    # Refit on everything for the deployed artifact — see docstring.
    final = model.__class__(**model.get_params())
    final.fit(X, y.map(to_int), sample_weight=y.map(class_weights(y)).values)

    final.save_model(ARTIFACTS_DIR / "classifier.json")
    (ARTIFACTS_DIR / "feature_columns.json").write_text(json.dumps(list(X.columns), indent=2))
    (ARTIFACTS_DIR / "label_classes.json").write_text(json.dumps(classes, indent=2))
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps({
        "n_weeks": len(X), "n_features": X.shape[1],
        "train_range": [str(X_train.index.min().date()), str(X_train.index.max().date())],
        "test_range": [str(X_test.index.min().date()), str(X_test.index.max().date())],
        "model": {"macro_f1": model_f1, "accuracy": model_acc},
        "baselines": comparison.drop(index="MODEL").to_dict(orient="index"),
        "beats_persistence": bool(model_f1 > persistence_f1),
    }, indent=2))

    importance = pd.Series(final.feature_importances_, index=X.columns).nlargest(15)
    print("\n=== Top 15 features by gain ===")
    print(importance.round(4).to_string())
    log.info("Saved artifacts to %s", ARTIFACTS_DIR)


if __name__ == "__main__":
    main()
