"""
Weekly Prices: Shared Daily->Weekly Conversion for Both Label Axes
--------------------------------------------------------------------

Both label axes (confidence_axis.py, control_axis.py) must agree
exactly on what "a week" means, or their scores would describe
different calendar spans and the final regime label would silently mix
them. That shared definition lives here — same reasoning as
model/regime_features.py holding the shared column lists.

READ THIS FIRST:
  - WEEKS ARE BUCKETED W-FRI, THEN LABELLED WITH THE FOLLOWING SUNDAY.
    Two different conventions are in play in this project and they must
    be reconciled deliberately:
      * Market weeks naturally end FRIDAY (pandas 'W-FRI' buckets run
        Saturday -> Friday).
      * The alternative-data side already resamples with pandas
        'W' (= 'W-SUN'), so its index is a SUNDAY.
    Resampling W-FRI and taking .last() gives a genuine Friday-close-
    to-Friday-close return, and — importantly — does the right thing
    for BTC-USD automatically: BTC trades every day, so the last
    observation in a Sat->Fri bucket IS the Friday close, which is
    exactly the equity-calendar alignment the confidence axis needs
    (see dataCollection/utility/market_source.py on why raw weekend rows are kept).
    The resulting Friday is then relabelled to that week's Sunday
    (+2 days) so the index joins EXACTLY against the feature matrix's
    weekly index. Doing this in one shared place is the point of this
    module.
  - HOLIDAY WEEKS ARE KEPT, NOT DROPPED, and every weekly frame is
    accompanied by a `trading_days` count so a caller can filter later
    without recomputing. On a week where Friday is a market holiday,
    the ETFs' last observation is Thursday while BTC still has Friday
    — a one-day mismatch that is accepted (and recorded here) rather
    than corrected, since correcting it would mean discarding real BTC
    data or fabricating an ETF close.
  - `trading_days` COUNTS THE EQUITY CALENDAR ONLY (BTC-USD excluded).
    Counting BTC's 7-day week would make every week look "full" and
    make the column useless for spotting holiday-shortened weeks.
  - SIMPLE (not log) RETURNS — the ladder is a weighted sum ACROSS
    assets and the dispersion is a cross-sectional std ACROSS assets;
    both aggregate correctly under simple returns. Nothing here
    compounds through time, which is where log returns would earn
    their keep.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from .paths import DATA_DIR

log = logging.getLogger(__name__)

MARKET_PRICES_PATH = DATA_DIR / "market_prices_daily.csv"

# BTC trades 7 days/week; counting it would defeat the purpose of
# flagging holiday-shortened EQUITY weeks. See module docstring.
NON_EQUITY_TICKERS = {"BTC-USD"}


def load_daily_prices(group: str | None = None) -> pd.DataFrame:
    """Loads the long price table, optionally filtered to one group
    ('ladder' / 'sector' / 'control'), and pivots it wide
    (index=date, columns=ticker)."""
    if not MARKET_PRICES_PATH.exists():
        raise FileNotFoundError(
            f"{MARKET_PRICES_PATH} not found — run `python -m dataCollection.utility.market_source` first"
        )
    frame = pd.read_csv(MARKET_PRICES_PATH, parse_dates=["date"])
    if group is not None:
        frame = frame[frame["group"] == group]
        if frame.empty:
            raise ValueError(f"No rows for group={group!r} in {MARKET_PRICES_PATH}")
    return frame.pivot(index="date", columns="ticker", values="close").sort_index()


def _friday_index_to_sunday(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """W-FRI bucket labels -> the Sunday ending that same week, so the
    index matches the alternative-data side's 'W'/'W-SUN' index."""
    return pd.DatetimeIndex(index + pd.Timedelta(days=2), name="week_ending")


def to_weekly_closes(wide_daily: pd.DataFrame) -> pd.DataFrame:
    """Friday-close-to-Friday-close weekly closes, indexed by the
    week's Sunday (see module docstring)."""
    weekly = wide_daily.resample("W-FRI").last()
    weekly.index = _friday_index_to_sunday(weekly.index)
    return weekly


def to_weekly_returns(wide_daily: pd.DataFrame) -> pd.DataFrame:
    """Simple weekly returns per ticker, indexed by the week's Sunday."""
    return to_weekly_closes(wide_daily).pct_change()


def weekly_trading_days(wide_daily: pd.DataFrame) -> pd.Series:
    """Number of EQUITY trading days observed in each week (BTC-USD
    excluded — see module docstring)."""
    equity_cols = [c for c in wide_daily.columns if c not in NON_EQUITY_TICKERS]
    if not equity_cols:
        raise ValueError("No equity columns available to count trading days")
    has_any = wide_daily[equity_cols].notna().any(axis=1)
    counts = has_any.resample("W-FRI").sum().astype(int)
    counts.index = _friday_index_to_sunday(counts.index)
    return counts.rename("trading_days")
