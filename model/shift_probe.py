"""
Shift Probe: Do Alt Signals Lead Regime CHANGE, Once Persistence Is Free?
------------------------------------------------------------------------------

Experiment 5. A diagnostic, not a deployed model. See docs/EXPERIMENTS.md
for the run log this feeds.

THE PROBLEM THIS EXISTS TO SOLVE. Experiments 1-4 asked "what regime is
next week?" using alternative data alone, and the one above-chance result
was the control axis (AUC 0.647 at 30/70 cut-points). But measured over
the 621 labelled weeks:

    confidence_score  autocorr(1) = 0.097   (≈ white noise)
    control_score     autocorr(1) = 0.487   (genuine memory)

Control is intrinsically more predictable FROM ITS OWN PAST. Many alt
features are rolling means and trends, so an alt-only model can
rediscover that autocorrelation indirectly and score above chance
without any consumer-mood signal being involved. Every previous result
on the control axis is ambiguous for exactly this reason.

THE DESIGN. Hand the model last week's realized state explicitly, and
measure the INCREMENT. Three feature sets per task:

    state  — last week's score/bucket/momentum only. The honest
             persistence baseline, expressed as a model rather than a
             heuristic.
    alt    — the 35 alternative-data columns. Experiments 1-4.
    both   — state + alt. The test.

THE CLAIM IS (both - state), NEVER `both` ON ITS OWN. A `both` model
will score well on control simply by learning persistence; that number
means nothing by itself. If `both` does not beat `state`, the
alternative data adds nothing and control's earlier edge was
autocorrelation leakage. Reported as the `lift_vs_state` column.

THREE TARGETS, all strictly forward-looking (see
regime_features.build_shift_target):
    level      reproduces the Experiment 3 task, so the state ablation
               is directly comparable to results already logged
    shift      |delta score| above its median — the regime-BREAK
               detector, and the point of this module
    direction  sign of delta score. Mean reversion makes this partly
               predictable from level alone, which is precisely what
               the state-only column measures.

WHY THIS FIXES THE BINDING CONSTRAINT OF EXPERIMENT 4. Tightening
quantile cut-points to isolate extremes shrank the test set to 25-50
weeks, where an AUC of 0.65 is indistinguishable from noise. `shift`
and `direction` keep every week: 620 rows vs 495 for `level`, with
classes balanced by construction. This is the first formulation in the
sequence that ADDS statistical power instead of trading it away.

WHY THE PREVIOUS WEEK IS NOT LOOKAHEAD, and why it still does not go in
features/: see the boundary note in regime_features.py above
STATE_PREFIX. Short version — week t-1's label is realized before week
t's features are observable, so using it is legitimate; but it is
price-derived, so it is quarantined here and prefixed `state_` so it
cannot be mistaken for alternative data in an importance table.

CAVEAT ON THE PERSISTENCE BASELINE. The `persistence_f1`/`persistence_acc`
columns for the `level` target compare against the previous RETAINED
week, and because the middle band is dropped those can be far apart —
at 20/80 cut-points, 49% of such pairs span more than 7 days, up to 126.
It remains the right naive competitor for that filtered task, but it is
not one-week persistence. The `shift` and `direction` targets drop no
rows, so their persistence baselines are literal.

Usage:
    python -m model.shift_probe
    python -m model.shift_probe --axis control --importance
    python -m model.shift_probe --shift-quantile 0.70   # rarer, larger breaks
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Reused verbatim from the axis probe so Experiment 5 is methodologically
# identical to Experiments 3-4 — same split, same model params, same
# baselines. Comparability across the log depends on this not drifting.
from .axis_probe import MODEL_PARAMS, RANDOM_STATE, _baselines, _fit_predict, _split
from .regime_features import (
    FEATURE_SETS,
    SHIFT_TARGETS,
    STATE_PREFIX,
    build_shift_target,
    build_state_features,
    load_shift_data,
)

log = logging.getLogger(__name__)

NOISE_NULL_DRAWS = 20


def noise_null_auc(target: str, n_weeks: int, draws: int = NOISE_NULL_DRAWS) -> float:
    """
    >>> CHANCE IS NOT 0.500 FOR DIFFERENCED TARGETS — READ BEFORE USING AUC <<<

    `shift` and `direction` are built from score_t - score_{t-1}, and the
    state features contain score_{t-1}. That shared term makes the target
    partly a deterministic function of the input REGARDLESS of whether the
    series carries any information: if score_t is pure noise, then
    sign(score_t - score_{t-1}) is largely sign(-score_{t-1}), so knowing
    the previous level predicts direction mechanically. It is arithmetic,
    not mean reversion in any economic sense.

    So this refits the state-only model on iid Gaussian series of the same
    length and split, giving the AUC attainable with zero information.
    Measured 2026-08-13 over 621 weeks:

        direction   0.818   <- the real null, not 0.500
        shift       0.645   <- the real null, not 0.500
        level       0.481   <- undifferenced, so genuinely ~0.500

    A `direction` model scoring 0.78 is therefore performing WORSE than
    nothing. Reporting it against 0.500 would have been a false positive
    with a very convincing-looking margin.
    """
    scores = []
    index = pd.date_range("2000-01-02", periods=n_weeks, freq="W")
    for seed in range(draws):
        series = pd.Series(np.random.default_rng(seed).normal(size=n_weeks), index=index)
        y = build_shift_target(series, target)
        X = build_state_features(series).loc[y.index]
        usable = X[f"{STATE_PREFIX}prev_score"].notna()
        X, y = X[usable], y[usable]
        X_train, X_test, y_train, y_test = _split(X, y)
        classes = sorted(y.unique())
        _, proba, _ = _fit_predict(X_train, y_train, X_test, classes, binary=True)
        scores.append(roc_auc_score((y_test == classes[1]).astype(int), proba[:, 1]))
    return float(np.mean(scores))


def probe(name: str, X: pd.DataFrame, y: pd.Series, want_importance: bool) -> dict:
    X_train, X_test, y_train, y_test = _split(X, y)
    classes = sorted(y.unique())
    predicted, proba, model = _fit_predict(X_train, y_train, X_test, classes, binary=True)

    result = {
        "task": name,
        "n_train": len(X_train), "n_test": len(X_test), "n_features": X.shape[1],
        "accuracy": accuracy_score(y_test, predicted),
        "macro_f1": f1_score(y_test, predicted, average="macro", zero_division=0),
        "auc": roc_auc_score((y_test == classes[1]).astype(int), proba[:, 1]),
    }
    for label, preds in _baselines(y_train, y_test).items():
        result[f"{label}_f1"] = f1_score(y_test, preds, average="macro", zero_division=0)
        result[f"{label}_acc"] = accuracy_score(y_test, preds)

    # Same model, shuffled labels — must land at chance. Non-negotiable:
    # the first 5-class model fit shuffled labels perfectly.
    rng = np.random.default_rng(0)
    shuffled = pd.Series(rng.permutation(y_train.values), index=y_train.index)
    shuffled_pred, shuffled_proba, _ = _fit_predict(
        X_train, shuffled, X_test, classes, binary=True
    )
    result["permuted_f1"] = f1_score(y_test, shuffled_pred, average="macro", zero_division=0)
    result["permuted_auc"] = roc_auc_score(
        (y_test == classes[1]).astype(int), shuffled_proba[:, 1]
    )

    if want_importance:
        gain = pd.Series(model.get_booster().get_score(importance_type="gain"))
        total = gain.sum()
        state_gain = gain[[c for c in gain.index if c.startswith(STATE_PREFIX)]].sum()
        result["state_gain_share"] = state_gain / total if total else np.nan
        result["_top_features"] = gain.sort_values(ascending=False).head(8) / total
    return result


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(
        description="Ablate persistence vs alternative data on regime-shift targets."
    )
    parser.add_argument("--axis", choices=("confidence", "control"), action="append",
                        help="Repeatable. Default: both axes.")
    parser.add_argument("--target", choices=SHIFT_TARGETS, action="append",
                        help="Repeatable. Default: all three.")
    parser.add_argument("--include-derived", action="store_true")
    parser.add_argument("--importance", action="store_true",
                        help="Report how much gain the state_ columns absorb.")
    parser.add_argument("--noise-null-weeks", type=int, default=621,
                        help="Series length for the iid-noise null (default: the "
                             "621 labelled weeks).")
    parser.add_argument("--shift-quantile", type=float, default=0.50,
                        help="|delta score| quantile above which a week counts as a "
                             "shift. 0.50 balances the classes; higher = rarer, "
                             "larger breaks (default: 0.50).")
    args = parser.parse_args()

    axes = args.axis or ["confidence", "control"]
    targets = args.target or list(SHIFT_TARGETS)

    results, importances = [], {}
    for axis in axes:
        for target in targets:
            for feature_set in FEATURE_SETS:
                X, y = load_shift_data(
                    axis, target, feature_set,
                    include_derived=args.include_derived,
                    shift_quantile=args.shift_quantile,
                )
                name = f"{axis} {target} [{feature_set}]"
                row = probe(name, X, y, args.importance and feature_set == "both")
                if "_top_features" in row:
                    importances[name] = row.pop("_top_features")
                results.append(row)

    frame = pd.DataFrame(results).set_index("task")

    # The whole point: how much does alt data add ON TOP of persistence?
    lift = {}
    for axis in axes:
        for target in targets:
            state_auc = frame.loc[f"{axis} {target} [state]", "auc"]
            state_f1 = frame.loc[f"{axis} {target} [state]", "macro_f1"]
            for feature_set in FEATURE_SETS:
                key = f"{axis} {target} [{feature_set}]"
                lift[key] = (frame.loc[key, "auc"] - state_auc,
                             frame.loc[key, "macro_f1"] - state_f1)
    frame["auc_lift_vs_state"] = [lift[i][0] for i in frame.index]
    frame["f1_lift_vs_state"] = [lift[i][1] for i in frame.index]

    # The differenced targets have a null far above 0.5 — see noise_null_auc.
    nulls = {t: noise_null_auc(t, args.noise_null_weeks) for t in targets}
    frame["noise_null_auc"] = [nulls[i.split()[1]] for i in frame.index]
    frame["auc_vs_noise_null"] = frame["auc"] - frame["noise_null_auc"]

    print("\n=== ABLATION (chance AUC = 0.500; classes balanced by construction) ===")
    print(frame[["n_train", "n_test", "n_features", "auc", "macro_f1",
                 "persistence_f1", "permuted_auc"]].round(3).to_string())

    print("\n=== THE ACTUAL QUESTION: lift of each set over state-only ===")
    print(frame[["auc", "auc_lift_vs_state", "macro_f1", "f1_lift_vs_state"]]
          .round(3).to_string())

    print("\n=== AGAINST THE CORRECT NULL (iid-noise series, not 0.500) ===")
    print(frame[["auc", "noise_null_auc", "auc_vs_noise_null"]].round(3).to_string())

    if importances:
        print("\n=== WHERE THE GAIN GOES in the `both` models ===")
        for name, top in importances.items():
            share = frame.loc[name, "state_gain_share"]
            print(f"\n  {name}  —  state_ columns absorb {share:.1%} of total gain")
            for feature, value in top.items():
                mark = "STATE" if feature.startswith(STATE_PREFIX) else "  alt"
                print(f"    {mark}  {feature:<34} {value:.3f}")

    print("\n=== VERDICT ===")
    for axis in axes:
        for target in targets:
            both = frame.loc[f"{axis} {target} [both]"]
            alt = frame.loc[f"{axis} {target} [alt]"]
            state = frame.loc[f"{axis} {target} [state]"]
            lift_auc = both["auc"] - state["auc"]
            null = nulls[target]
            if both["auc"] <= null:
                verdict = f"BELOW the zero-information null ({null:.3f})"
            elif lift_auc > 0.03 and both["auc"] > max(0.55, null):
                verdict = "alt data ADDS to persistence"
            elif alt["auc"] > 0.55 and state["auc"] > 0.55:
                verdict = "alt-only edge is explained by autocorrelation"
            else:
                verdict = "no signal beyond persistence"
            print(f"  {axis:<11} {target:<10} state {state['auc']:.3f} | "
                  f"alt {alt['auc']:.3f} | both {both['auc']:.3f} "
                  f"(lift {lift_auc:+.3f}) -> {verdict}")


if __name__ == "__main__":
    main()
