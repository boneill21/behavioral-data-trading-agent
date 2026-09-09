"""
Confidence Axis: The Risk-Ladder Spread (LABEL side)
--------------------------------------------------------

One of the two axes of the regime ground truth. Measures how far
capital actually rotated UP or DOWN a fixed risk ladder in a given
week — a behavioural read on confidence ("did people move toward risk
or toward safety?") rather than a directional read on the market
("did stocks go up?").

The ladder, ordered SAFEST -> RISKIEST, with its fixed ordinal weight:

    GLD      gold                        -2.5
    IEF      7-10y Treasuries            -1.5
    HYG      high-yield credit           -0.5
    USMV     low-beta equities           +0.5
    SPHB     high-beta equities          +1.5
    BTC-USD  bitcoin                     +2.5

confidence_score = sum(weight_i * scaled_return_i) over the 6 rungs.
Weights sum to zero, so the score is a long-short spread: positive =
rotation toward risk, negative = rotation toward safety.

READ THIS FIRST:
  - WHY FIXED ORDINAL WEIGHTS, NOT TRAILING-VOLATILITY WEIGHTS. A
    data-driven risk weight is least reliable exactly when this label
    matters most. In a genuine flight-to-safety event gold's ROLE
    flips (it becomes what everyone runs toward) while its trailing
    volatility is still describing its pre-crisis behaviour — so a
    vol-derived weight would misprice the safest rung precisely during
    the tail events the label is supposed to capture. The same is true
    in the other direction for bitcoin, which behaves as a
    risk-on speculative asset in most regimes but can trade as a
    liquidity source in others. Fixed ordinal weights encode each
    asset's STRUCTURAL role, which is stable, instead of its recent
    statistical behaviour, which is not.
  - WHY THE RETURNS ARE SCALED ANYWAY (AND WHY THAT ISN'T THE SAME
    THING). A rung's influence on a weighted SUM is
    weight x that rung's return volatility. Unscaled, the effective
    influences would be roughly BTC 22, GLD 5, SPHB 4.5, IEF 1.2 —
    i.e. `confidence_score` would collapse into "did bitcoin go up
    this week," and the gold/Treasury rungs whose flight-to-safety
    behaviour motivated this design would become rounding errors.
    Each rung's return is therefore divided by a FIXED scale divisor
    before weighting. Note what is and isn't data-driven here: the
    divisors put the rungs on a comparable scale, while the ORDINAL
    WEIGHTS still carry the entire risk ordering. The divisors are
    constants set ONCE (below), never re-estimated on a rolling
    window, so gold does NOT get quietly down-weighted in a crisis the
    way inverse-volatility scaling would down-weight it.
  - SCALE DIVISORS ARE LONG-RUN WEEKLY RETURN STANDARD DEVIATIONS,
    measured once from full available history and then hard-coded as
    structural constants. Measured 2026-08-12 (full history vs
    since-2015, which agreed closely — these are stable, not
    regime-dependent): BTC 9.15/9.17%, SPHB 3.65/3.71%, GLD
    2.40/2.12%, USMV 1.86/1.98%, HYG 1.54/1.28%, IEF 0.89/0.88%.
    They are deliberately ROUND numbers — false precision would imply
    they were fitted, and re-measuring them on new data is exactly
    what this design avoids. Treat them as part of the label
    DEFINITION: changing them redefines the ground truth and
    invalidates comparisons against previously trained models.
  - A WEEK NEEDS ALL SIX RUNGS OR IT SCORES NaN. A partial ladder
    isn't a weaker reading of the same quantity — with weights summing
    to zero, dropping a rung leaves an unbalanced long-short spread
    that is systematically biased in whichever direction the missing
    rung sat. In practice this only excludes pre-2014-09 weeks, before
    BTC-USD exists.
  - THE SCORE IS CONTEMPORANEOUS HERE — indexed by the week it
    DESCRIBES, not the week it predicts. The forward shift that makes
    this a predictive label lives in build_regime_labels.py, applied
    exactly once, so no two modules can each apply it.

Output: data/labels_confidence_weekly.csv
    week_ending, confidence_score, trading_days, ret_<TICKER> x6

Setup:
    Run `python -m dataCollection.utility.market_source` first.
    Run standalone (from "Data Pipelining/"): python -m labels.confidence_axis
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .weekly_prices import load_daily_prices, to_weekly_returns, weekly_trading_days
from .paths import DATA_DIR

log = logging.getLogger(__name__)

OUTPUT_PATH = DATA_DIR / "labels_confidence_weekly.csv"

# Safest -> riskiest. Sums to zero: this is a long-short spread.
LADDER_WEIGHTS = {
    "GLD": -2.5,
    "IEF": -1.5,
    "HYG": -0.5,
    "USMV": 0.5,
    "SPHB": 1.5,
    "BTC-USD": 2.5,
}

# Fixed structural constants — NOT re-estimated. See module docstring.
SCALE_DIVISORS = {
    "GLD": 0.022,
    "IEF": 0.009,
    "HYG": 0.014,
    "USMV": 0.019,
    "SPHB": 0.037,
    "BTC-USD": 0.092,
}

LADDER_TICKERS = list(LADDER_WEIGHTS)


def build_confidence_axis() -> pd.DataFrame:
    daily = load_daily_prices(group="ladder")
    missing = [t for t in LADDER_TICKERS if t not in daily.columns]
    if missing:
        raise ValueError(
            f"Ladder tickers missing from data/market_prices_daily.csv: {missing} — "
            "re-run `python -m dataCollection.utility.market_source`"
        )

    returns = to_weekly_returns(daily)[LADDER_TICKERS]
    scaled = returns / pd.Series(SCALE_DIVISORS)
    weighted = scaled * pd.Series(LADDER_WEIGHTS)

    # All six rungs required — a partial ladder is a biased spread,
    # not a noisier estimate of the same thing (see docstring).
    complete = returns.notna().all(axis=1)
    score = weighted.sum(axis=1).where(complete)

    out = pd.DataFrame({"confidence_score": score.round(6)})
    out["trading_days"] = weekly_trading_days(daily).reindex(out.index)
    for ticker in LADDER_TICKERS:
        out[f"ret_{ticker}"] = returns[ticker].round(6)

    out = out[out.index >= returns.dropna(how="all").index.min()]
    log.info(
        "Confidence axis: %d weeks (%s to %s), %d scored",
        len(out), out.index.min().date(), out.index.max().date(),
        int(out["confidence_score"].notna().sum()),
    )
    return out


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    frame = build_confidence_axis()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_PATH)
    log.info("Saved %s", OUTPUT_PATH)
    scored = frame["confidence_score"].dropna()
    print(f"\nconfidence_score: n={len(scored)}  mean={scored.mean():.3f}  "
          f"std={scored.std():.3f}  min={scored.min():.2f}  max={scored.max():.2f}")


if __name__ == "__main__":
    main()
