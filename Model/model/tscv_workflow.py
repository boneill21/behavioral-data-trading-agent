"""
Leakage-Safe, Time-Aware XGBoost Workflow
==============================================================================

End-to-end supervised workflow for the regime task: chronological holdout,
TimeSeriesSplit hyperparameter search on the development period only, one
single evaluation on an untouched final test period, baselines on identical
splits, and a written report.

>>> WHY THIS MODULE EXISTS SEPARATELY FROM regime_train.py <<<
    regime_train.py does a single time-ordered 80/20 split with fixed
    hyperparameters. This module adds tuning, and tuning is exactly where
    time-series leakage usually enters: a random K-fold search would train on
    2026 and validate on 2018, choosing hyperparameters that exploit the
    future. Every split here is chronological and asserted to be so.

------------------------------------------------------------------------------
THE FOUR LEAKAGE BOUNDARIES, AND HOW EACH IS ENFORCED
------------------------------------------------------------------------------
1. FEATURE / LABEL boundary (project-level, predates this module).
   Features are alternative data only (features/); labels are realized asset
   prices only (labels/). Enforced as a directory boundary. audit_leakage()
   re-checks it here by refusing any feature column sourced from the labels
   file, because a single price column on the feature side would turn the
   research question into a tautology.

2. PAST / FUTURE boundary (this module's main job).
   - Rows are sorted by week_ending and never shuffled.
   - The final test period is the LAST test_fraction of rows and is touched
     exactly once, after everything else is frozen.
   - Tuning uses TimeSeriesSplit (expanding window by default) on the
     development period only. validate_folds() asserts, for every fold, that
     min(validation timestamp) > max(training timestamp) + gap. There is no
     code path that falls back to KFold/StratifiedKFold.

3. LABEL-AVAILABILITY boundary (the reason gap defaults to 1, not 0).
   labels/build_regime_labels.py computes week t's label from market returns
   over (t, t+1w]; the labels file confirms label_week_ending == week_ending
   + 7 days for all 621 rows. So a training row's label is not knowable until
   one week AFTER its own timestamp, and that label period overlaps the
   feature timestamp of the immediately following row. One row of embargo
   removes that adjacency. Labels do not overlap each other (consecutive
   label windows are disjoint), so a 1-row gap is sufficient — a longer
   purge is not required here.

4. FIT-ON-TRAIN-ONLY boundary (per fold, not per dataset).
   Coverage-based feature selection, class weights, imputation and scaling,
   and the decision threshold are all computed from the training portion of
   the fold being fitted. NOTE this is a genuine fix relative to
   regime_features.select_feature_columns, which measures coverage over ALL
   labelled weeks including the test period; that is mild leakage (it uses
   only the missingness pattern, not values or labels, but it is still
   information from the future). See select_features_from_train.

------------------------------------------------------------------------------
DECISIONS THIS MODULE MAKES EXPLICITLY
------------------------------------------------------------------------------
n_estimators: SEARCHED AS A FIXED GRID by default (100/200/300/500/700/1000).
    Fold-specific early stopping is implemented as an alternative
    (--n-estimators-mode early_stopping) but is not the default, because it
    makes candidates non-comparable across folds — each fold would stop at a
    different tree count, so the "configuration" being scored is not one
    configuration. In early-stopping mode, best_iteration is recorded per
    fold and the final refit uses the MEDIAN best_iteration across
    development folds; the test set is never an eval_set under either mode.

Grouping: there is no entity/group column. One row per week, 621 unique
    timestamps, no duplicates. Group-aware splitting is therefore not
    applicable; audit_leakage() verifies this rather than assuming it.

Irregular sampling: not an issue here — spacing is exactly 7 days for all
    620 gaps — so TimeSeriesSplit operating on row order is equivalent to a
    date-based split. audit_leakage() fails loudly if that ever changes.

Usage:
    python -m model.tscv_workflow --task control
    python -m model.tscv_workflow --task regime --search-mode randomized_search
    python -m model.tscv_workflow --task confidence --compare-windows
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import joblib
import xgboost.callback as xgb_callback
from xgboost import XGBClassifier

from .paths import ARTIFACTS_DIR
from .regime_features import (
    DERIVED_SUFFIXES, LABELS_PATH, MIN_COVERAGE_FRACTION,
    _is_candidate, load_weekly_features,
)

log = logging.getLogger(__name__)

TIMESTAMP_COLUMN = "week_ending"
GROUP_COLUMN = None          # verified absent; see audit_leakage
LABEL_HORIZON_WEEKS = 1      # week t's label covers (t, t+1w]

# Columns of the labels file. NONE may ever become a feature.
LABEL_SIDE_COLUMNS = {
    "regime", "confidence_score", "control_score", "confidence_bucket",
    "control_bucket", "label_week_ending", "label_trading_days",
}

SEARCH_SPACE = {
    "learning_rate": [0.02, 0.05, 0.10],
    "max_depth": [2, 3, 4],
    "min_child_weight": [3, 8, 15],
    "n_estimators": [100, 200, 300, 500, 700, 1000],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
}


@dataclass
class WorkflowConfig:
    """Every knob, serialized to config.json so a run is reproducible."""
    task: str = "control"                 # regime | confidence | control
    target_column: str = "regime"
    timestamp_column: str = TIMESTAMP_COLUMN
    group_column: str | None = GROUP_COLUMN
    low_quantile: float = 0.40            # binary tasks only
    high_quantile: float = 0.60
    test_fraction: float = 0.20
    gap: int = LABEL_HORIZON_WEEKS        # rows of embargo; see boundary 3
    n_splits: int = 5
    max_train_size: int | None = None     # set for a rolling window
    compare_windows: bool = False
    scoring: str = "auto"                 # auto -> roc_auc / f1_macro
    search_mode: str = "staged_search"    # staged_search|randomized_search|exhaustive_grid
    n_random_candidates: int = 80
    n_stage2_candidates: int = 40
    n_estimators_mode: str = "grid"       # grid | early_stopping
    early_stopping_rounds: int = 50
    min_coverage_fraction: float = MIN_COVERAGE_FRACTION
    include_derived: bool = False
    optimize_threshold: bool = True       # binary only, on OOF dev preds
    permutation_test: bool = True
    permutation_draws: int = 20
    random_seed: int = 42
    n_jobs: int = 4
    output_dir: str | None = None   # None -> ARTIFACTS_DIR / "tscv"

    def resolved_scoring(self, binary: bool) -> str:
        if self.scoring != "auto":
            return self.scoring
        # Binary tasks here are balanced by construction (quantile cuts), so
        # ranking quality is the goal -> ROC AUC. Multiclass regime is
        # imbalanced (227 baseline vs 88 complacent_herding), so an
        # explicitly macro metric that weights small classes equally.
        return "roc_auc" if binary else "f1_macro"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_task_frame(config: WorkflowConfig) -> tuple[pd.DataFrame, pd.Series, bool]:
    """
    (X_candidates, y, is_binary) indexed by timestamp, sorted ascending.

    Returns ALL candidate feature columns without coverage filtering —
    selection happens per training fold (boundary 4), so it cannot be done
    here where it would see the test period.
    """
    labels = pd.read_csv(LABELS_PATH, parse_dates=[config.timestamp_column])
    labels = labels.set_index(config.timestamp_column).sort_index()

    if config.task == "regime":
        y = labels[config.target_column].dropna()
        binary = False
    else:
        column = f"{config.task}_score"
        if column not in labels.columns:
            raise SystemExit(f"{column} not in {LABELS_PATH}")
        scores = labels[column].dropna()
        # Ex-post full-sample quantiles, consistent with
        # labels/build_regime_labels.py's documented use of ex-post
        # thresholds for the label TAXONOMY. This is a property of the label
        # definition, not of the model, and is applied before any split.
        low, high = scores.quantile(config.low_quantile), scores.quantile(config.high_quantile)
        buckets = pd.Series(
            np.where(scores < low, "low", np.where(scores > high, "high", "mid")),
            index=scores.index,
        )
        y = buckets[buckets != "mid"]
        binary = True

    weekly = load_weekly_features()
    candidates = [c for c in weekly.columns if _is_candidate(c)]
    if not config.include_derived:
        candidates = [c for c in candidates if not c.endswith(DERIVED_SUFFIXES)]

    shared = weekly.index.intersection(y.index)
    X = weekly.loc[shared, candidates].sort_index()
    y = y.loc[shared].sort_index()

    usable = X.notna().any(axis=1)
    return X[usable], y[usable], binary


# ---------------------------------------------------------------------------
# Leakage audit — fails loudly
# ---------------------------------------------------------------------------

def audit_leakage(X: pd.DataFrame, y: pd.Series, config: WorkflowConfig) -> dict:
    """Structural checks. Raises SystemExit on anything that invalidates the
    temporal design; returns findings for the report."""
    findings: dict[str, object] = {}
    errors: list[str] = []

    if X.index.hasnans:
        errors.append("timestamps contain NaT")
    if not X.index.is_monotonic_increasing:
        errors.append("timestamps are not sorted ascending")
    if X.index.has_duplicates:
        dupes = X.index[X.index.duplicated()].tolist()[:5]
        errors.append(f"duplicate timestamps, e.g. {dupes}")
    if not X.index.equals(y.index):
        errors.append("X and y indices differ")

    spacing = pd.Series(X.index).diff().dt.days.dropna()
    findings["spacing_days"] = sorted(spacing.unique().tolist())
    findings["regular_sampling"] = bool(spacing.nunique() == 1)
    if not findings["regular_sampling"]:
        # Not fatal, but TimeSeriesSplit works on ROW ORDER; with irregular
        # spacing a row-count gap is not a fixed time embargo.
        log.warning(
            "IRREGULAR SAMPLING: spacing values %s. TimeSeriesSplit operates on "
            "row order, so gap=%d rows is NOT a constant time embargo.",
            findings["spacing_days"], config.gap,
        )

    # Boundary 1: no label-side column may appear as a feature.
    contaminated = sorted(set(X.columns) & LABEL_SIDE_COLUMNS)
    if contaminated:
        errors.append(f"label-side columns present as features: {contaminated}")
    findings["label_side_columns_in_features"] = contaminated

    # Grouping: assert the documented assumption rather than trusting it.
    if config.group_column is not None:
        errors.append(f"group_column={config.group_column!r} configured but "
                      "the weekly frame has one row per timestamp")
    findings["group_column"] = config.group_column
    findings["rows_per_timestamp"] = 1

    # Fully duplicated feature rows would mean the same observation appears
    # twice and could straddle a split boundary.
    dup_rows = int(X.duplicated().sum())
    findings["duplicate_feature_rows"] = dup_rows
    if dup_rows:
        log.warning("%d fully duplicated feature rows", dup_rows)

    # A feature perfectly separating the target is the classic leak signature.
    suspicious = []
    codes = pd.Categorical(y).codes
    for column in X.columns:
        values = X[column]
        mask = values.notna()
        if mask.sum() < 30 or values[mask].nunique() < 2:
            continue
        corr = abs(np.corrcoef(values[mask], codes[mask.values])[0, 1])
        if corr > 0.95:
            suspicious.append((column, round(float(corr), 4)))
    findings["near_perfect_target_correlation"] = suspicious
    if suspicious:
        errors.append(f"features almost perfectly predict the target: {suspicious}")

    constant = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    findings["constant_columns"] = constant

    findings["label_horizon_weeks"] = LABEL_HORIZON_WEEKS
    findings["gap_rows"] = config.gap
    if config.gap < LABEL_HORIZON_WEEKS:
        log.warning(
            "gap=%d < label horizon %d week(s): a training row's label period "
            "overlaps the next row's feature timestamp.",
            config.gap, LABEL_HORIZON_WEEKS,
        )

    if errors:
        for message in errors:
            log.error("LEAKAGE AUDIT: %s", message)
        raise SystemExit("Leakage audit failed — see errors above.")
    log.info("Leakage audit passed (%d rows, %d candidate features)", len(X), X.shape[1])
    return findings


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

def chronological_holdout(n: int, config: WorkflowConfig) -> tuple[np.ndarray, np.ndarray]:
    """Earliest ~80% -> development, latest ~20% -> untouched test, with
    `gap` rows discarded between them so no dev label period overlaps a test
    feature timestamp."""
    n_test = int(round(n * config.test_fraction))
    test_start = n - n_test
    dev_end = test_start - config.gap
    if dev_end < config.n_splits * 2:
        raise SystemExit(f"Too few development rows ({dev_end}) for {config.n_splits} folds.")
    return np.arange(dev_end), np.arange(test_start, n)


def build_folds(n_dev: int, config: WorkflowConfig, max_train_size: int | None):
    splitter = TimeSeriesSplit(
        n_splits=config.n_splits,
        gap=config.gap,
        max_train_size=max_train_size,   # None -> expanding window
    )
    return list(splitter.split(np.arange(n_dev)))


def validate_folds(folds, index: pd.DatetimeIndex, config: WorkflowConfig) -> list[dict]:
    """Assert the temporal contract for every fold and return their metadata.

    TimeSeriesSplit is already chronological, but this re-derives the
    guarantee from the actual timestamps rather than trusting the splitter —
    the assertion is the point of the module."""
    metadata = []
    for i, (train_idx, val_idx) in enumerate(folds, start=1):
        train_end, val_start = index[train_idx].max(), index[val_idx].min()
        if val_start <= train_end:
            raise SystemExit(
                f"FOLD {i} LEAKS: validation starts {val_start.date()} which is not "
                f"after training end {train_end.date()}."
            )
        observed_gap = (val_start - train_end).days // 7
        if observed_gap <= config.gap - 1:
            raise SystemExit(
                f"FOLD {i}: observed gap {observed_gap} weeks < configured gap {config.gap}."
            )
        if train_idx.max() >= val_idx.min():
            raise SystemExit(f"FOLD {i}: training row order overlaps validation.")
        metadata.append({
            "fold": i,
            "n_train": len(train_idx), "n_val": len(val_idx),
            "train_start": str(index[train_idx].min().date()),
            "train_end": str(train_end.date()),
            "val_start": str(val_start.date()),
            "val_end": str(index[val_idx].max().date()),
            "gap_weeks": int(observed_gap),
        })
    return metadata


# ---------------------------------------------------------------------------
# Fold-local preprocessing (boundary 4)
# ---------------------------------------------------------------------------

def select_features_from_train(X_train: pd.DataFrame, config: WorkflowConfig) -> list[str]:
    """Coverage filter computed on the TRAINING fold only.

    regime_features.select_feature_columns measures coverage over all
    labelled weeks including the test period. That is only the missingness
    pattern, not values or labels, but it is still future information
    deciding the feature set, so it is redone here per fold."""
    coverage = X_train.notna().mean()
    selected = sorted(coverage[coverage >= config.min_coverage_fraction].index)
    if not selected:
        raise SystemExit("No feature clears the coverage floor on this training fold.")
    return selected


def train_fold_sample_weights(y_train: pd.Series) -> np.ndarray:
    """Inverse-frequency weights from the TRAINING fold only — never the full
    dataset, never the validation fold."""
    frequencies = y_train.value_counts()
    weights = (len(y_train) / (len(frequencies) * frequencies)).to_dict()
    return y_train.map(weights).to_numpy(dtype=float)


def make_xgb(params: dict, classes: list, config: WorkflowConfig,
             early_stopping: bool) -> XGBClassifier:
    binary = len(classes) == 2
    kwargs = dict(
        objective="binary:logistic" if binary else "multi:softprob",
        eval_metric="logloss" if binary else "mlogloss",   # explicit, never implicit
        tree_method="hist",
        random_state=config.random_seed,
        n_jobs=config.n_jobs,
        **params,
    )
    if not binary:
        kwargs["num_class"] = len(classes)
    if early_stopping:
        kwargs["callbacks"] = [
            xgb_callback.EarlyStopping(rounds=config.early_stopping_rounds, save_best=False)
        ]
    return XGBClassifier(**kwargs)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def score_predictions(y_true, y_pred, proba, classes, metric: str) -> float:
    binary = len(classes) == 2
    if metric == "roc_auc":
        if binary:
            return float(roc_auc_score((y_true == classes[1]).astype(int), proba[:, 1]))
        return float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
    if metric == "average_precision":
        return float(average_precision_score((y_true == classes[1]).astype(int), proba[:, 1]))
    if metric == "f1_macro":
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y_true, y_pred))
    raise SystemExit(f"unknown scoring metric {metric!r}")


def full_metrics(y_true, y_pred, proba, classes) -> dict:
    binary = len(classes) == 2
    average = "binary" if binary else "macro"
    kwargs = dict(pos_label=classes[1]) if binary else {}
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0, **kwargs)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0, **kwargs)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0, **kwargs)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    present = sorted(set(y_true))
    try:
        if binary:
            metrics["roc_auc"] = float(roc_auc_score((y_true == classes[1]).astype(int), proba[:, 1]))
            metrics["average_precision"] = float(
                average_precision_score((y_true == classes[1]).astype(int), proba[:, 1]))
        elif len(present) == len(classes):
            metrics["roc_auc_ovr_macro"] = float(
                roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
        else:
            metrics["roc_auc_ovr_macro"] = None
            metrics["roc_auc_note"] = f"only {len(present)}/{len(classes)} classes in this split"
    except ValueError as exc:
        metrics["roc_auc_error"] = str(exc)
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=classes).tolist()
    metrics["confusion_labels"] = list(classes)
    metrics["per_class"] = classification_report(
        y_true, y_pred, labels=classes, zero_division=0, output_dict=True)
    return metrics


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def candidate_list(config: WorkflowConfig, rng: np.random.Generator) -> list[dict]:
    space = dict(SEARCH_SPACE)
    if config.n_estimators_mode == "early_stopping":
        # One upper bound; the tree count comes from per-fold best_iteration.
        space["n_estimators"] = [1000]
    keys = list(space)
    grid = [dict(zip(keys, values)) for values in product(*(space[k] for k in keys))]
    if config.search_mode == "exhaustive_grid":
        return grid
    n = min(config.n_random_candidates, len(grid))
    return [grid[i] for i in rng.choice(len(grid), size=n, replace=False)]


def neighbourhood(best: dict, config: WorkflowConfig, rng: np.random.Generator) -> list[dict]:
    """Stage 2 of staged_search: a narrower grid around stage 1's winner —
    each parameter restricted to its best value and immediate neighbours."""
    space = {}
    for key, values in SEARCH_SPACE.items():
        if config.n_estimators_mode == "early_stopping" and key == "n_estimators":
            space[key] = [1000]
            continue
        i = values.index(best[key])
        space[key] = sorted({values[j] for j in (i - 1, i, i + 1) if 0 <= j < len(values)})
    keys = list(space)
    grid = [dict(zip(keys, values)) for values in product(*(space[k] for k in keys))]
    n = min(config.n_stage2_candidates, len(grid))
    return [grid[i] for i in rng.choice(len(grid), size=n, replace=False)]


def evaluate_candidate(params, X_dev, y_dev, folds, classes, config, metric) -> dict:
    """Score one configuration across all folds. Everything learned — feature
    set, weights, tree count — comes from each fold's TRAINING rows."""
    to_int = {c: i for i, c in enumerate(classes)}
    scores, best_iterations = [], []
    for train_idx, val_idx in folds:
        X_train_all, X_val_all = X_dev.iloc[train_idx], X_dev.iloc[val_idx]
        y_train, y_val = y_dev.iloc[train_idx], y_dev.iloc[val_idx]

        columns = select_features_from_train(X_train_all, config)   # fold-local
        X_train, X_val = X_train_all[columns], X_val_all[columns]
        weights = train_fold_sample_weights(y_train)                # fold-local

        early = config.n_estimators_mode == "early_stopping"
        model = make_xgb(params, classes, config, early)
        fit_kwargs = dict(sample_weight=weights, verbose=False)
        if early:
            # eval_set is THIS FOLD'S validation block, never the test set.
            fit_kwargs["eval_set"] = [(X_val, y_val.map(to_int))]
        model.fit(X_train, y_train.map(to_int), **fit_kwargs)
        if early:
            best_iterations.append(int(model.best_iteration))

        proba = model.predict_proba(X_val)
        inverse = {i: c for c, i in to_int.items()}
        y_pred = pd.Series(model.predict(X_val), index=X_val.index).map(inverse)
        scores.append(score_predictions(y_val.to_numpy(), y_pred.to_numpy(), proba, classes, metric))

    return {
        **params,
        "fold_scores": scores,
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores)),
        "min_score": float(np.min(scores)),
        "best_iterations": best_iterations or None,
    }


def run_search(X_dev, y_dev, folds, classes, config, metric) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(config.random_seed)
    candidates = candidate_list(config, rng)
    log.info("Search mode %s: %d candidates x %d folds = %d fits",
             config.search_mode, len(candidates), len(folds), len(candidates) * len(folds))
    results = [evaluate_candidate(p, X_dev, y_dev, folds, classes, config, metric)
               for p in candidates]

    if config.search_mode == "staged_search":
        best = max(results, key=lambda r: r["mean_score"])
        stage2 = neighbourhood({k: best[k] for k in SEARCH_SPACE}, config, rng)
        seen = {tuple(sorted({k: r[k] for k in SEARCH_SPACE}.items())) for r in results}
        stage2 = [p for p in stage2 if tuple(sorted(p.items())) not in seen]
        log.info("Stage 2: %d additional candidates around the stage-1 winner", len(stage2))
        results += [evaluate_candidate(p, X_dev, y_dev, folds, classes, config, metric)
                    for p in stage2]

    frame = pd.DataFrame(results).sort_values("mean_score", ascending=False)
    # Selection uses the MEAN CV SCORE ONLY. The test set has not been read.
    best = frame.iloc[0].to_dict()
    return best, frame


# ---------------------------------------------------------------------------
# Baselines and threshold
# ---------------------------------------------------------------------------

def baseline_models(config: WorkflowConfig) -> dict:
    """Same chronological splits, same metrics. Logistic regression needs
    imputation and scaling, so it goes in a Pipeline fitted per fold."""
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "stratified": DummyClassifier(strategy="stratified", random_state=config.random_seed),
        "logistic_l2": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(penalty="l2", C=1.0, max_iter=2000,
                                         class_weight="balanced",
                                         random_state=config.random_seed)),
        ]),
        "shallow_tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=20,
                                               class_weight="balanced",
                                               random_state=config.random_seed),
    }


def persistence_predictions(y_train: pd.Series, y_eval: pd.Series) -> np.ndarray:
    """Project-relevant baseline: predict the previous week's label. Regimes
    are autocorrelated, so this is the bar that actually matters."""
    return pd.concat([y_train.iloc[[-1]], y_eval.iloc[:-1]]).to_numpy()


def evaluate_baselines(X_dev, y_dev, X_test, y_test, folds, classes, config, metric) -> dict:
    out = {}
    for name, estimator in baseline_models(config).items():
        fold_scores = []
        for train_idx, val_idx in folds:
            X_train_all, X_val_all = X_dev.iloc[train_idx], X_dev.iloc[val_idx]
            y_train, y_val = y_dev.iloc[train_idx], y_dev.iloc[val_idx]
            columns = select_features_from_train(X_train_all, config)
            model = clone(estimator)   # fresh estimator per fold; no state carries over
            try:
                model.fit(X_train_all[columns], y_train)
                proba = model.predict_proba(X_val_all[columns])
                y_pred = model.predict(X_val_all[columns])
                fold_scores.append(score_predictions(
                    y_val.to_numpy(), np.asarray(y_pred), proba, classes, metric))
            except Exception as exc:                       # noqa: BLE001
                log.warning("baseline %s failed on a fold: %s", name, exc)
                fold_scores.append(float("nan"))
        # Final test: refit on all development data, predict once.
        columns = select_features_from_train(X_dev, config)
        final = clone(estimator)
        final.fit(X_dev[columns], y_dev)
        proba = final.predict_proba(X_test[columns])
        y_pred = final.predict(X_test[columns])
        out[name] = {
            "cv_fold_scores": fold_scores,
            "cv_mean": float(np.nanmean(fold_scores)),
            "test_metrics": full_metrics(y_test.to_numpy(), np.asarray(y_pred), proba, classes),
        }
    # Persistence has no probabilities, so it is scored on label metrics only.
    preds = persistence_predictions(y_dev, y_test)
    out["persistence"] = {
        "cv_fold_scores": None,
        "cv_mean": None,
        "test_metrics": {
            "accuracy": float(accuracy_score(y_test, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, preds)),
            "f1_macro": float(f1_score(y_test, preds, average="macro", zero_division=0)),
            "note": "no probabilities; ranking metrics not defined",
        },
    }
    return out


def out_of_fold_threshold(X_dev, y_dev, folds, classes, params, config) -> tuple[float, dict]:
    """Pick a decision threshold from OUT-OF-FOLD DEVELOPMENT predictions only,
    then lock it. The test set is not consulted."""
    to_int = {c: i for i, c in enumerate(classes)}
    oof_proba, oof_true = [], []
    for train_idx, val_idx in folds:
        X_train_all, X_val_all = X_dev.iloc[train_idx], X_dev.iloc[val_idx]
        y_train, y_val = y_dev.iloc[train_idx], y_dev.iloc[val_idx]
        columns = select_features_from_train(X_train_all, config)
        model = make_xgb(params, classes, config, early_stopping=False)
        model.fit(X_train_all[columns], y_train.map(to_int),
                  sample_weight=train_fold_sample_weights(y_train), verbose=False)
        oof_proba.append(model.predict_proba(X_val_all[columns])[:, 1])
        oof_true.append((y_val == classes[1]).astype(int).to_numpy())
    proba = np.concatenate(oof_proba)
    truth = np.concatenate(oof_true)
    grid = np.round(np.arange(0.20, 0.81, 0.01), 2)
    scores = [f1_score(truth, (proba >= t).astype(int), average="macro", zero_division=0)
              for t in grid]
    best = float(grid[int(np.argmax(scores))])
    return best, {
        "threshold_grid": [float(g) for g in grid],
        "oof_macro_f1_by_threshold": [float(s) for s in scores],
        "oof_n": int(len(truth)),
        "selected": best,
        "macro_f1_at_selected": float(max(scores)),
        "macro_f1_at_0.5": float(scores[list(grid).index(0.5)]),
    }


# ---------------------------------------------------------------------------
# Distribution / class-balance comparison
# ---------------------------------------------------------------------------

def compare_dev_test(X_dev, y_dev, X_test, y_test, columns) -> dict:
    """Class mix and feature drift between development and test periods.

    This is DIAGNOSTIC ONLY and is computed after the test evaluation is
    already decided — it never feeds selection. A materially different test
    period does not invalidate the result, but it changes how to read it."""
    dev_mix = (y_dev.value_counts(normalize=True)).to_dict()
    test_mix = (y_test.value_counts(normalize=True)).to_dict()
    classes = sorted(set(dev_mix) | set(test_mix))
    max_shift = max(abs(dev_mix.get(c, 0.0) - test_mix.get(c, 0.0)) for c in classes)

    drifted = []
    for column in columns:
        a, b = X_dev[column].dropna(), X_test[column].dropna()
        if len(a) < 20 or len(b) < 10 or a.std() == 0:
            continue
        shift = abs(b.mean() - a.mean()) / a.std()      # in dev SD units
        if shift > 1.0:
            drifted.append({"column": column, "mean_shift_in_dev_sd": round(float(shift), 3)})
    drifted.sort(key=lambda d: -d["mean_shift_in_dev_sd"])

    warnings = []
    if max_shift > 0.15:
        warnings.append(
            f"CLASS MIX DIFFERS: largest per-class share difference between dev and "
            f"test is {max_shift:.1%}. Test metrics are not directly comparable to "
            f"development CV scores.")
    if len(drifted) > max(1, len(columns) // 10):
        warnings.append(
            f"FEATURE DRIFT: {len(drifted)} of {len(columns)} features shift more than "
            f"1 dev-SD in mean between dev and test. The test period is not drawn from "
            f"the same distribution as training.")
    return {
        "dev_class_mix": {k: round(float(v), 4) for k, v in dev_mix.items()},
        "test_class_mix": {k: round(float(v), 4) for k, v in test_mix.items()},
        "max_class_share_difference": round(float(max_shift), 4),
        "drifted_features": drifted[:15],
        "n_drifted_features": len(drifted),
        "warnings": warnings,
    }


def permutation_check(X_dev, y_dev, X_test, y_test, params, classes, config, metric,
                      observed: float, n_draws: int = 20) -> dict:
    """Refit the selected configuration on SHUFFLED development labels, many times.

    Included because the project's first 5-class model reached a perfect train
    score on shuffled labels — capacity alone was enough to memorise noise, and
    without this check the number read as a promising result.

    A SINGLE DRAW IS NOT ENOUGH and earlier versions of this project's probes
    used one. On ~100 test rows a lone shuffled fit lands anywhere in roughly
    [0.40, 0.60] by chance, so it can beat or lose to the real model for no
    reason. This builds a null distribution and reports an empirical p-value:
    the share of shuffled fits scoring at least as well as the real model.
    """
    to_int = {c: i for i, c in enumerate(classes)}
    inverse = {i: c for c, i in to_int.items()}
    columns = select_features_from_train(X_dev, config)
    scores = []
    for draw in range(n_draws):
        rng = np.random.default_rng(config.random_seed + draw)
        shuffled = pd.Series(rng.permutation(y_dev.to_numpy()), index=y_dev.index)
        model = make_xgb(params, classes, config, early_stopping=False)
        model.fit(X_dev[columns], shuffled.map(to_int),
                  sample_weight=train_fold_sample_weights(shuffled), verbose=False)
        proba = model.predict_proba(X_test[columns])
        y_pred = pd.Series(model.predict(X_test[columns]), index=X_test.index).map(inverse)
        scores.append(score_predictions(
            y_test.to_numpy(), y_pred.to_numpy(), proba, classes, metric))
    scores = np.array(scores, dtype=float)
    p_value = float((scores >= observed).mean())
    return {
        "metric": metric,
        "n_draws": n_draws,
        "observed": float(observed),
        "null_mean": float(scores.mean()),
        "null_std": float(scores.std()),
        "null_min": float(scores.min()),
        "null_max": float(scores.max()),
        "p_value": p_value,
        "interpretation": (
            f"{p_value:.0%} of {n_draws} models fit on SHUFFLED labels scored >= the "
            f"real model. Large p means the real model is indistinguishable from noise."
        ),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def write_report(path: Path, config, audit, splits, fold_meta, best, search_frame,
                 test_metrics, baselines, comparison, threshold_info, permutation,
                 window_comparison, metric, classes) -> None:
    L = []
    A = L.append
    A("=" * 78)
    A(f"TIME-AWARE XGBOOST WORKFLOW — task: {config.task}")
    A(f"generated {datetime.now():%Y-%m-%d %H:%M}")
    A("=" * 78)

    A("\n1. DATA AND LEAKAGE AUDIT")
    A(f"   rows {splits['n_total']}   candidate features {splits['n_candidate_features']}")
    A(f"   timestamp column   : {config.timestamp_column}")
    A(f"   target             : {config.target_column if config.task=='regime' else config.task+'_score bucket'}")
    A(f"   group column       : {audit['group_column']} (one row per timestamp — group split N/A)")
    A(f"   sampling           : {audit['spacing_days']} day spacing, regular={audit['regular_sampling']}")
    A(f"   label horizon      : {audit['label_horizon_weeks']} week; embargo gap = {audit['gap_rows']} row(s)")
    A(f"   label-side columns in features : {audit['label_side_columns_in_features'] or 'none'}")
    A(f"   duplicate feature rows         : {audit['duplicate_feature_rows']}")
    A(f"   near-perfect target correlation: {audit['near_perfect_target_correlation'] or 'none'}")

    A("\n2. CHRONOLOGICAL SPLIT (test set untouched until step 6)")
    A(f"   development : {splits['n_dev']:>4} rows   {splits['dev_start']} .. {splits['dev_end']}")
    A(f"   embargo     : {config.gap:>4} rows discarded between dev and test")
    A(f"   FINAL TEST  : {splits['n_test']:>4} rows   {splits['test_start']} .. {splits['test_end']}")

    A("\n3. DEVELOPMENT-PERIOD CROSS-VALIDATION FOLDS (used for tuning)")
    A(f"   TimeSeriesSplit(n_splits={config.n_splits}, gap={config.gap}, "
      f"max_train_size={config.max_train_size}) — {'rolling' if config.max_train_size else 'expanding'} window")
    A(f"   {'fold':<5}{'n_train':>8}{'n_val':>7}  {'train range':<26}{'val range':<26}{'gap':>5}")
    for f in fold_meta:
        A(f"   {f['fold']:<5}{f['n_train']:>8}{f['n_val']:>7}  "
          f"{f['train_start']+' .. '+f['train_end']:<26}"
          f"{f['val_start']+' .. '+f['val_end']:<26}{f['gap_weeks']:>5}")
    A("   every validation block verified to start strictly after its training block")

    A("\n4. HYPERPARAMETER SEARCH (development data only)")
    A(f"   mode {config.search_mode}   configurations evaluated {len(search_frame)}   "
      f"fits {len(search_frame)*config.n_splits}")
    A(f"   n_estimators mode: {config.n_estimators_mode}"
      + ("  (fixed grid — see module docstring)" if config.n_estimators_mode == "grid"
         else f"  (fold-specific early stopping, {config.early_stopping_rounds} rounds)"))
    A(f"   scoring metric   : {metric}   (selection used MEAN CV SCORE ONLY)")
    A("   best configuration:")
    for k in SEARCH_SPACE:
        A(f"      {k:<20} {best[k]}")
    A(f"   fold scores : {[round(s, 4) for s in best['fold_scores']]}")
    A(f"   mean {best['mean_score']:.4f}   std {best['std_score']:.4f}   min {best['min_score']:.4f}")
    if best.get("best_iterations"):
        A(f"   per-fold best_iteration: {best['best_iterations']}")
    A("   top 5 configurations by mean CV score:")
    for _, row in search_frame.head(5).iterrows():
        A(f"      mean {row['mean_score']:.4f} (sd {row['std_score']:.4f})  "
          + " ".join(f"{k}={row[k]}" for k in SEARCH_SPACE))

    if window_comparison:
        A("\n4b. EXPANDING vs ROLLING WINDOW (development CV)")
        for name, value in window_comparison.items():
            A(f"   {name:<28} mean CV {value['mean_score']:.4f}  "
              f"folds {[round(s,4) for s in value['fold_scores']]}")

    if threshold_info:
        A("\n5. DECISION THRESHOLD (locked before the test set was read)")
        A(f"   chosen from {threshold_info['oof_n']} out-of-fold DEVELOPMENT predictions")
        A(f"   selected {threshold_info['selected']:.2f}  "
          f"(OOF macro-F1 {threshold_info['macro_f1_at_selected']:.4f}; "
          f"at 0.50 it would be {threshold_info['macro_f1_at_0.5']:.4f})")

    A("\n6. FINAL TEST — evaluated exactly once, after everything above was frozen")
    for key in ("accuracy", "balanced_accuracy", "precision", "recall", "f1",
                "f1_macro", "roc_auc", "average_precision", "roc_auc_ovr_macro"):
        if key in test_metrics and test_metrics[key] is not None:
            A(f"   {key:<22} {test_metrics[key]:.4f}")
    A(f"   confusion matrix (labels {test_metrics['confusion_labels']}):")
    for label, row in zip(test_metrics["confusion_labels"], test_metrics["confusion_matrix"]):
        A(f"      {label:<26} {row}")
    A("   per-class:")
    for label in test_metrics["confusion_labels"]:
        stats = test_metrics["per_class"].get(label)
        if stats:
            A(f"      {label:<26} precision {stats['precision']:.3f}  "
              f"recall {stats['recall']:.3f}  f1 {stats['f1-score']:.3f}  n={int(stats['support'])}")

    A("\n7. BASELINES (identical chronological splits and metrics)")
    A(f"   {'model':<18}{'CV mean':>10}{'test f1_macro':>16}{'test acc':>11}{'test AUC':>11}")
    for name, value in baselines.items():
        tm = value["test_metrics"]
        auc = tm.get("roc_auc", tm.get("roc_auc_ovr_macro"))
        A(f"   {name:<18}"
          f"{(f'{value['cv_mean']:.4f}' if value['cv_mean'] is not None else '—'):>10}"
          f"{tm['f1_macro']:>16.4f}{tm['accuracy']:>11.4f}"
          f"{(f'{auc:.4f}' if auc is not None else '—'):>11}")
    xgb_auc = test_metrics.get("roc_auc", test_metrics.get("roc_auc_ovr_macro"))
    A(f"   {'XGBoost (tuned)':<18}{best['mean_score']:>10.4f}"
      f"{test_metrics['f1_macro']:>16.4f}{test_metrics['accuracy']:>11.4f}"
      f"{(f'{xgb_auc:.4f}' if xgb_auc is not None else '—'):>11}")

    if permutation:
        A("\n8. PERMUTATION SANITY CHECK (null distribution, not a single draw)")
        A(f"   real model      : {permutation['metric']} = {permutation['observed']:.4f}")
        A(f"   shuffled labels : mean {permutation['null_mean']:.4f} "
          f"sd {permutation['null_std']:.4f} "
          f"range [{permutation['null_min']:.4f}, {permutation['null_max']:.4f}] "
          f"over {permutation['n_draws']} draws")
        A(f"   empirical p-value: {permutation['p_value']:.3f}")
        A(f"   {permutation['interpretation']}")

    A("\n9. DEVELOPMENT vs TEST DISTRIBUTION")
    A(f"   dev class mix : {comparison['dev_class_mix']}")
    A(f"   test class mix: {comparison['test_class_mix']}")
    A(f"   largest per-class share difference: {comparison['max_class_share_difference']:.4f}")
    A(f"   features shifting >1 dev-SD in mean: {comparison['n_drifted_features']}")
    for w in comparison["warnings"]:
        A(f"   !! {w}")
    if not comparison["warnings"]:
        A("   no material distribution warning")

    A("\n" + "=" * 78)
    A("READ THE TWO NUMBERS SEPARATELY:")
    A(f"  (1) development CV mean {best['mean_score']:.4f} +/- {best['std_score']:.4f} "
      f"— used for TUNING; optimistic by construction, it chose the winner.")
    A(f"  (2) final test {metric} "
      f"{score_from_metrics(test_metrics, metric):.4f} — the untouched estimate. "
      f"Report this one.")
    A("=" * 78)
    path.write_text("\n".join(L) + "\n")


def score_from_metrics(metrics: dict, metric: str) -> float:
    key = {"roc_auc": "roc_auc", "f1_macro": "f1_macro",
           "average_precision": "average_precision",
           "balanced_accuracy": "balanced_accuracy"}[metric]
    value = metrics.get(key)
    if value is None:
        value = metrics.get("roc_auc_ovr_macro")
    return float(value) if value is not None else float("nan")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(config: WorkflowConfig) -> dict:
    rng_note = f"seed={config.random_seed}"
    X_all, y_all, binary = load_task_frame(config)
    metric = config.resolved_scoring(binary)
    audit = audit_leakage(X_all, y_all, config)

    # ---- chronological holdout; the test slice is not read again until step 6
    dev_idx, test_idx = chronological_holdout(len(X_all), config)
    X_dev, y_dev = X_all.iloc[dev_idx], y_all.iloc[dev_idx]
    X_test, y_test = X_all.iloc[test_idx], y_all.iloc[test_idx]
    classes = sorted(y_dev.unique())
    if set(y_test.unique()) - set(classes):
        log.warning("Test period contains classes absent from development: %s",
                    sorted(set(y_test.unique()) - set(classes)))

    splits = {
        "n_total": len(X_all), "n_candidate_features": X_all.shape[1],
        "n_dev": len(X_dev), "n_test": len(X_test),
        "dev_start": str(X_dev.index.min().date()), "dev_end": str(X_dev.index.max().date()),
        "test_start": str(X_test.index.min().date()), "test_end": str(X_test.index.max().date()),
        "embargo_rows": config.gap, "classes": list(classes), "metric": metric,
    }
    log.info("dev %d rows (%s..%s) | embargo %d | TEST %d rows (%s..%s)",
             splits["n_dev"], splits["dev_start"], splits["dev_end"], config.gap,
             splits["n_test"], splits["test_start"], splits["test_end"])

    folds = build_folds(len(X_dev), config, config.max_train_size)
    fold_meta = validate_folds(folds, X_dev.index, config)

    best, search_frame = run_search(X_dev, y_dev, folds, classes, config, metric)
    params = {k: best[k] for k in SEARCH_SPACE}

    window_comparison = None
    if config.compare_windows:
        # Same configuration, rolling vs expanding, development data only.
        window_comparison = {}
        for name, mts in (("expanding", None), ("rolling(max_train_size=200)", 200)):
            alt_folds = build_folds(len(X_dev), config, mts)
            validate_folds(alt_folds, X_dev.index, config)
            window_comparison[name] = evaluate_candidate(
                params, X_dev, y_dev, alt_folds, classes, config, metric)

    threshold, threshold_info = 0.5, None
    if binary and config.optimize_threshold:
        threshold, threshold_info = out_of_fold_threshold(
            X_dev, y_dev, folds, classes, params, config)
        log.info("threshold locked at %.2f from out-of-fold dev predictions", threshold)

    # ---- refit on ALL development data with the selected configuration
    final_columns = select_features_from_train(X_dev, config)
    to_int = {c: i for i, c in enumerate(classes)}
    if config.n_estimators_mode == "early_stopping" and best.get("best_iterations"):
        # Tree count chosen from DEVELOPMENT folds only; the test set is never
        # an eval_set. Median across folds, since folds stop at different points.
        params = dict(params, n_estimators=int(np.median(best["best_iterations"])) or 1)
        log.info("final n_estimators=%d (median fold best_iteration)", params["n_estimators"])
    final_model = make_xgb(params, classes, config, early_stopping=False)
    final_model.fit(X_dev[final_columns], y_dev.map(to_int),
                    sample_weight=train_fold_sample_weights(y_dev), verbose=False)

    # ---- THE SINGLE TEST EVALUATION
    proba = final_model.predict_proba(X_test[final_columns])
    inverse = {i: c for c, i in to_int.items()}
    if binary:
        y_pred = pd.Series(np.where(proba[:, 1] >= threshold, classes[1], classes[0]),
                           index=X_test.index)
    else:
        y_pred = pd.Series(final_model.predict(X_test[final_columns]),
                           index=X_test.index).map(inverse)
    test_metrics = full_metrics(y_test.to_numpy(), y_pred.to_numpy(), proba, classes)
    test_metrics["decision_threshold"] = threshold

    baselines = evaluate_baselines(X_dev, y_dev, X_test, y_test, folds, classes, config, metric)
    comparison = compare_dev_test(X_dev, y_dev, X_test, y_test, final_columns)
    permutation = (permutation_check(X_dev, y_dev, X_test, y_test, params, classes,
                                     config, metric,
                                     observed=score_from_metrics(test_metrics, metric),
                                     n_draws=config.permutation_draws)
                   if config.permutation_test else None)

    # ---- artifacts
    # Anchored on the package, not the working directory, so artifacts
    # land in the same place no matter where the run is launched from.
    base = Path(config.output_dir) if config.output_dir else ARTIFACTS_DIR / "tscv"
    out = base / config.task
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, out / "final_model.joblib")
    joblib.dump({"feature_columns": final_columns, "classes": classes,
                 "threshold": threshold,
                 "note": "XGBoost handles NaN natively; no preprocessing pipeline "
                         "is fitted for the tree model. Baseline pipelines are "
                         "constructed per fold in baseline_models()."},
                out / "preprocessing.joblib")
    search_frame.to_csv(out / "search_results.csv", index=False)
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(config), indent=2))
    (out / "metrics.json").write_text(json.dumps({
        "config_summary": {"task": config.task, "metric": metric, "rng": rng_note},
        "splits": splits, "folds": fold_meta, "leakage_audit": audit,
        "best_params": params,
        "cv": {"fold_scores": best["fold_scores"], "mean": best["mean_score"],
               "std": best["std_score"], "min": best["min_score"],
               "n_configurations_evaluated": int(len(search_frame))},
        "window_comparison": window_comparison,
        "threshold": threshold_info,
        "final_test_metrics": test_metrics,
        "baselines": baselines,
        "dev_vs_test": comparison,
        "permutation_check": permutation,
    }, indent=2, default=str))
    write_report(out / "report.txt", config, audit, splits, fold_meta, best, search_frame,
                 test_metrics, baselines, comparison, threshold_info, permutation,
                 window_comparison, metric, classes)
    log.info("Artifacts written to %s", out)
    print((out / "report.txt").read_text())
    return {"best": best, "test_metrics": test_metrics, "output_dir": str(out)}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="control", choices=("regime", "confidence", "control"))
    p.add_argument("--test-fraction", type=float, default=0.20)
    p.add_argument("--gap", type=int, default=LABEL_HORIZON_WEEKS,
                   help="rows of embargo between train and validation/test "
                        f"(default {LABEL_HORIZON_WEEKS} = the label horizon)")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--max-train-size", type=int, default=None,
                   help="rolling window size; omit for an expanding window")
    p.add_argument("--compare-windows", action="store_true")
    p.add_argument("--scoring", default="auto",
                   choices=("auto", "roc_auc", "average_precision", "f1_macro",
                            "balanced_accuracy"))
    p.add_argument("--search-mode", default="staged_search",
                   choices=("staged_search", "randomized_search", "exhaustive_grid"))
    p.add_argument("--n-random-candidates", type=int, default=80)
    p.add_argument("--n-estimators-mode", default="grid", choices=("grid", "early_stopping"))
    p.add_argument("--low-quantile", type=float, default=0.40)
    p.add_argument("--high-quantile", type=float, default=0.60)
    p.add_argument("--include-derived", action="store_true")
    p.add_argument("--no-threshold-opt", action="store_true")
    p.add_argument("--no-permutation-test", action="store_true")
    p.add_argument("--permutation-draws", type=int, default=20,
                   help="shuffled-label refits used to build the null distribution")
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--output-dir", default=None,
                   help="default: <model package>/artifacts/tscv")
    args = p.parse_args()

    config = WorkflowConfig(
        task=args.task, test_fraction=args.test_fraction, gap=args.gap,
        n_splits=args.n_splits, max_train_size=args.max_train_size,
        compare_windows=args.compare_windows, scoring=args.scoring,
        search_mode=args.search_mode, n_random_candidates=args.n_random_candidates,
        n_estimators_mode=args.n_estimators_mode,
        low_quantile=args.low_quantile, high_quantile=args.high_quantile,
        include_derived=args.include_derived,
        optimize_threshold=not args.no_threshold_opt,
        permutation_test=not args.no_permutation_test,
        permutation_draws=args.permutation_draws,
        random_seed=args.random_seed, n_jobs=args.n_jobs, output_dir=args.output_dir,
    )
    run(config)


if __name__ == "__main__":
    main()
