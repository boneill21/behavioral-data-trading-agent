"""
Control Axis: Volatility-Normalized Sector Return Dispersion (LABEL side)
------------------------------------------------------------------------------

The second axis of the regime ground truth. Where the confidence axis
asks "did capital move toward risk or safety?", this one asks whether
participants were acting on DIFFERENTIATED views (a sense of
agency/control) or herding on a single external narrative (an absence
of it).

Measured as the cross-sectional standard deviation of the 11 SPDR
sector ETFs' weekly returns, volatility-normalized, then z-scored on a
rolling window. Wide dispersion = sector selection is doing real work,
winners and losers diverge on differentiated views = HIGH control.
Narrow dispersion = everything is pushed by one macro force and
individual judgement doesn't matter = LOW control.

READ THIS FIRST:
  - ^SKEW WAS DESIGNED INTO THIS AXIS AND THEN REMOVED ON EVIDENCE.
    The original design paired dispersion (mechanical, price-derived)
    with ^SKEW (behavioural, options-derived) and assigned a
    directional regime only when both agreed — the premise being that
    two proxies of the same latent construct, drawn from different
    data-generating processes, would corroborate each other, and that
    weeks where they disagreed were genuinely ambiguous. MEASURED
    2026-08-12, THAT PREMISE IS FALSE: the two agree on only 46-51% of
    weeks (i.e. at or below chance) and correlate -0.09 to -0.19
    depending on the z-score window. They behave as near-independent
    signals, so an agreement gate would not have been certifying
    corroborated evidence — it would have been filtering on a coin
    flip, while cutting the usable weeks per regime from ~27 to ~13 at
    this project's history length. ^SKEW is therefore retained in the
    OUTPUT as a diagnostic column but contributes NOTHING to
    `control_score`. Do not re-add it without re-running that test.
  - DISPERSION IS VOLATILITY-NORMALIZED, AND THIS IS NOT OPTIONAL.
    Raw cross-sectional dispersion rises mechanically in high-
    volatility weeks: when everything moves more, the spread between
    sectors widens whether or not anyone is expressing a
    differentiated view. Since the confidence axis is itself
    return/risk-driven, un-normalized dispersion would partly
    re-measure it and the two "independent" axes would collapse toward
    one. CONFIRMED WORKING (2026-08-12): after normalization,
    corr(dispersion, confidence_score) = +0.017 — the axes are
    genuinely orthogonal, which is the property the whole two-axis
    design depends on.
  - WHY A TRAILING-VOL DENOMINATOR AND NOT THE WEEK'S OWN MEAN
    ABSOLUTE RETURN. The obvious normalizer — this week's average
    absolute sector move — approaches zero in quiet weeks and the
    ratio explodes. A trailing 13-week realized volatility of the
    equal-weight sector index is smooth, stays well away from zero,
    and cannot be driven there by a single quiet week.
  - THE SIGN CONVENTION IS VERIFIED, NOT ASSUMED. Sorted into
    quintiles by market return, normalized dispersion forms an
    inverted U — lowest in both the worst weeks (0.959) and the best
    (0.946), highest in the middle (~1.23) — and in the 20 worst weeks
    it sits below its overall median (0.849 vs 0.945). That is the
    documented "correlations spike in a crash" behaviour, confirming
    LOW dispersion = herding = LOW control.
  - Z-SCORING IS ROLLING (5 YEARS), NOT EXPANDING. An expanding
    window was tried first and is unusable here: these series carry a
    strong secular trend (mean ^SKEW rose from ~119 in 2007 to ~149 in
    2024; normalized dispersion drifts up over the sample), so an
    expanding z-score largely encodes HOW LATE IN HISTORY a week falls
    rather than anything about control — the expanding
    `z_skew_inverted` came out negative in 21 of 22 years. A rolling
    window compares each week to its own era instead, which is also
    the more meaningful semantics for a regime ("unusual for its
    time," not "unusual versus 1999"). 260 weeks was chosen over 156:
    the era-bias difference is small (mean |yearly mean| 0.414 vs
    0.379) while a 3-year window risks absorbing a genuine multi-year
    regime toward zero, and 5 years matches the rolling window
    dataCollection/daily/sentiment_proxies_source.py already uses.
  - STILL POINT-IN-TIME. Week t is normalized using only weeks up to
    and including t — the same normalization-leakage rule
    dataCollection/backfills/trends_backfill.py documents. The one deliberate ex-post
    step in this pipeline is the QUANTILE THRESHOLD in
    build_regime_labels.py, which defines the regime taxonomy over the
    study period; it is not a licence to leak here.
  - CONTEMPORANEOUS — indexed by the week it DESCRIBES. The forward
    shift that makes this a predictive label is applied exactly once,
    in build_regime_labels.py.

Output: data/labels_control_weekly.csv
    week_ending, control_score, dispersion_raw, dispersion_normalized,
    sectors_available, skew_mean, skew_days
  (skew_mean/skew_days are DIAGNOSTIC ONLY — not part of control_score.)

Setup:
    Run `python -m dataCollection.utility.market_source` first.
    Run standalone (from "Data Pipelining/"): python -m labels.control_axis
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .weekly_prices import load_daily_prices, to_weekly_returns
from .paths import DATA_DIR

log = logging.getLogger(__name__)

OUTPUT_PATH = DATA_DIR / "labels_control_weekly.csv"

VOL_WINDOW_WEEKS = 13
VOL_MIN_PERIODS = 8
ZSCORE_WINDOW_WEEKS = 260  # 5 years — see docstring
ZSCORE_MIN_WEEKS = 52
MIN_SECTORS_REQUIRED = 8  # of 11 — XLC (2018) and XLRE (2015) start late


def _rolling_zscore(series: pd.Series) -> pd.Series:
    """Point-in-time rolling z-score (week t uses only weeks <= t)."""
    rolling = series.rolling(ZSCORE_WINDOW_WEEKS, min_periods=ZSCORE_MIN_WEEKS)
    std = rolling.std()
    return (series - rolling.mean()) / std.where(std > 0)


def build_control_axis() -> pd.DataFrame:
    sector_returns = to_weekly_returns(load_daily_prices(group="sector"))

    available = sector_returns.notna().sum(axis=1)
    enough = available >= MIN_SECTORS_REQUIRED

    dispersion_raw = sector_returns.std(axis=1, ddof=1).where(enough)

    # Trailing realized vol of the equal-weight sector index — what
    # keeps this axis from re-measuring the confidence axis.
    equal_weight_return = sector_returns.mean(axis=1).where(enough)
    vol = equal_weight_return.rolling(
        VOL_WINDOW_WEEKS, min_periods=VOL_MIN_PERIODS
    ).std()
    dispersion_normalized = dispersion_raw / vol.where(vol > 0)

    frame = pd.DataFrame(
        {
            "control_score": _rolling_zscore(dispersion_normalized),
            "dispersion_raw": dispersion_raw,
            "dispersion_normalized": dispersion_normalized,
            "sectors_available": available,
        }
    )

    # DIAGNOSTIC ONLY — deliberately not part of control_score.
    skew = load_daily_prices(group="control")["^SKEW"].to_frame("^SKEW")
    skew_weekly = skew.resample("W-FRI").agg({"^SKEW": ["mean", "count"]})["^SKEW"]
    skew_weekly.index = pd.DatetimeIndex(
        skew_weekly.index + pd.Timedelta(days=2), name="week_ending"
    )
    frame["skew_mean"] = skew_weekly["mean"].reindex(frame.index)
    frame["skew_days"] = skew_weekly["count"].reindex(frame.index).fillna(0).astype(int)

    frame = frame[frame["dispersion_raw"].notna()]
    log.info(
        "Control axis: %d weeks (%s to %s), %d scored",
        len(frame), frame.index.min().date(), frame.index.max().date(),
        int(frame["control_score"].notna().sum()),
    )
    return frame.round(6)


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    frame = build_control_axis()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_PATH)
    log.info("Saved %s", OUTPUT_PATH)
    scored = frame["control_score"].dropna()
    print(f"\ncontrol_score: n={len(scored)}  mean={scored.mean():.3f}  "
          f"std={scored.std():.3f}  min={scored.min():.2f}  max={scored.max():.2f}")


if __name__ == "__main__":
    main()
