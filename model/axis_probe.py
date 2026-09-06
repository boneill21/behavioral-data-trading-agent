"""
Axis Probe: Is EITHER Confidence or Control Predictable On Its Own?
------------------------------------------------------------------------

A diagnostic, not a deployed model. The 5-class regime task showed no
signal (holdout macro-F1 0.206 against a 0.206 stratified-random
baseline), but that formulation asks the model to get BOTH axes right
simultaneously — so a real effect on one axis could be hidden by noise
on the other.

This splits the question. Each of Atwater's two axes is posed as its own
balanced binary problem ('high' vs 'low', middle band dropped — see
regime_features.load_axis_data), so:
  - chance accuracy is exactly 50% and chance AUC exactly 0.5, making
    "no signal" unambiguous rather than a judgement call;
  - a result on one axis cannot be diluted by the other.

WHAT A RESULT MEANS HERE:
  - Both axes at chance  -> the alternative data does not track
    next-week market behaviour at this horizon. That is a finding, not
    a failure, and it is the honest answer if it holds.
  - One axis above chance -> the 5-class formulation was obscuring a
    real effect, and the project should refocus on that axis.
  Either outcome is more informative than more hyperparameter search on
  the 5-class task.

READ THIS FIRST:
  - EVERY RUN INCLUDES A PERMUTATION TEST. The same model is retrained
    on randomly shuffled labels. If it scores above chance THERE, the
    evaluation itself is broken and the real number means nothing. This
    is included because the first 5-class model achieved a perfect
    train score on shuffled labels — capacity alone was enough to
    memorise noise — and that would have been invisible without this
    check.
  - BASELINES, ALWAYS. majority / stratified / persistence, as in
    regime_train.py. Regimes are autocorrelated, so persistence is the
    bar that matters.
  - THE SPLIT IS TIME-ORDERED. Never random — see regime_train.py.
  - RAW FEATURES ONLY by default (~35, not 148). See
    regime_features.select_feature_columns on why the derived variants
    are excluded.

Usage:
    python -m model.axis_probe
    python -m model.axis_probe --include-derived     # sanity-check the wider set
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

from .regime_features import load_axis_data, load_training_data

log = logging.getLogger(__name__)

TEST_FRACTION = 0.2
RANDOM_STATE = 42

# Deliberately conservative: measured 2026-08-13, the looser default
# (300 estimators, depth 3, min_child_weight 1) fit randomised labels
# perfectly.
MODEL_PARAMS = dict(
    n_estimators=100,
    max_depth=2,
    learning_rate=0.05,
    min_child_weight=15,
    reg_lambda=5.0,
    gamma=0.5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
)


def _split(X, y):
    cut = int(len(X) * (1 - TEST_FRACTION))
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]


def _fit_predict(X_train, y_train, X_test, classes, binary: bool):
    to_int = {c: i for i, c in enumerate(classes)}
    params = dict(MODEL_PARAMS)
    params["objective"] = "binary:logistic" if binary else "multi:softprob"
    if not binary:
        params["num_class"] = len(classes)
    model = XGBClassifier(**params)
    model.fit(X_train, y_train.map(to_int))
    inverse = {i: c for c, i in to_int.items()}
    predicted = pd.Series(model.predict(X_test), index=X_test.index).map(inverse)
    proba = model.predict_proba(X_test)
    return predicted, proba, model


def _baselines(y_train, y_test):
    rng = np.random.default_rng(RANDOM_STATE)
    frequencies = y_train.value_counts() / len(y_train)
    previous = pd.concat([y_train.iloc[[-1]], y_test.iloc[:-1]])
    return {
        "majority": np.full(len(y_test), y_train.value_counts().idxmax()),
        "stratified": rng.choice(frequencies.index, size=len(y_test), p=frequencies.values),
        "persistence": previous.values,
    }


def probe(name: str, X: pd.DataFrame, y: pd.Series, binary: bool) -> dict:
    X_train, X_test, y_train, y_test = _split(X, y)
    classes = sorted(y.unique())
    predicted, proba, _ = _fit_predict(X_train, y_train, X_test, classes, binary)

    result = {
        "task": name,
        "n_train": len(X_train), "n_test": len(X_test), "n_features": X.shape[1],
        "accuracy": accuracy_score(y_test, predicted),
        "macro_f1": f1_score(y_test, predicted, average="macro", zero_division=0),
    }
    if binary:
        positive = classes[1]
        result["auc"] = roc_auc_score((y_test == positive).astype(int), proba[:, 1])

    for label, preds in _baselines(y_train, y_test).items():
        result[f"{label}_f1"] = f1_score(y_test, preds, average="macro", zero_division=0)
        result[f"{label}_acc"] = accuracy_score(y_test, preds)

    # Same model, shuffled labels — must land at chance.
    rng = np.random.default_rng(0)
    shuffled = pd.Series(rng.permutation(y_train.values), index=y_train.index)
    shuffled_pred, _, _ = _fit_predict(X_train, shuffled, X_test, classes, binary)
    result["permuted_f1"] = f1_score(y_test, shuffled_pred, average="macro", zero_division=0)
    return result


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Probe each regime axis separately.")
    parser.add_argument("--include-derived", action="store_true")
    parser.add_argument("--sweep", action="store_true",
                        help="Try progressively more extreme label cut-points.")
    args = parser.parse_args()

    # (low, high) quantile pairs, loosest first. Tightening trades
    # sample size for class separation — see load_axis_data.
    cut_points = [(0.40, 0.60), (0.30, 0.70), (0.20, 0.80), (0.10, 0.90)] \
        if args.sweep else [(0.40, 0.60)]

    results = []
    for axis in ("confidence", "control"):
        for low, high in cut_points:
            X, y = load_axis_data(axis, args.include_derived, low, high)
            label = f"{axis} {int(low*100)}/{int(high*100)}"
            results.append(probe(label, X, y, binary=True))

    X, y = load_training_data(include_derived=args.include_derived)
    results.append(probe("5-class regime", X, y, binary=False))

    frame = pd.DataFrame(results).set_index("task")
    print("\n=== MODEL vs BASELINES (macro-F1) ===")
    print(frame[["n_train", "n_test", "n_features", "macro_f1",
                 "majority_f1", "stratified_f1", "persistence_f1"]].round(3).to_string())
    print("\n=== ACCURACY (binary tasks are balanced, so chance = 0.500) ===")
    cols = ["accuracy", "majority_acc", "stratified_acc", "persistence_acc"]
    if "auc" in frame.columns:
        cols.insert(1, "auc")
    print(frame[cols].round(3).to_string())
    print("\n=== SANITY: score on SHUFFLED labels (must be ~chance) ===")
    print(frame[["macro_f1", "permuted_f1"]].round(3).to_string())

    print("\n=== VERDICT ===")
    for task, row in frame.iterrows():
        best_baseline = max(row["majority_f1"], row["stratified_f1"], row["persistence_f1"])
        margin = row["macro_f1"] - best_baseline
        auc_note = ""
        if not pd.isna(row.get("auc", np.nan)):
            auc_note = f", AUC {row['auc']:.3f}"
        verdict = "BEATS baselines" if margin > 0.05 else "at/below chance"
        print(f"  {task:<22} macro-F1 {row['macro_f1']:.3f} vs best baseline "
              f"{best_baseline:.3f} ({margin:+.3f}){auc_note} -> {verdict}")


if __name__ == "__main__":
    main()
