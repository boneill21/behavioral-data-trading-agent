"""
Market Source: Raw Daily Price History for LABEL Construction
------------------------------------------------------------------

Pulls daily total-return price history for the asset universe used to
build this project's regime GROUND TRUTH (see labels/). Unlike every
other module in sources/, this one collects ASSET-PRICE data, not
alternative/consumer data.

>>> READ THIS FIRST — THE FEATURE/LABEL BOUNDARY <<<
  This module's output is LABEL-side data ONLY. It must NEVER be
  joined into data/feature_matrix.csv, added to model/regime_features.py's
  column lists, or otherwise used as a model input.

  The whole design of the regime model rests on this separation:
  features are alternative data observable AT prediction time; labels
  are realized asset-price outcomes that are UNKNOWN at prediction
  time. Leaking any column produced here into the feature side would
  turn the research question ("can consumer/alternative data predict
  asset-price regimes?") into a tautology, because the model would be
  partly predicting price movement from price movement.

  This is not a hypothetical risk — the feature/label boundary blurred
  once already during design, which is exactly why label construction
  lives in its own top-level package (labels/) rather than in
  features/, and why this warning is at the top of this file.

WHAT IT PULLS (three groups, all via yfinance):
  - 'ladder'  — the confidence-axis risk ladder, ordered safest to
                riskiest: GLD, IEF, HYG, USMV, SPHB, BTC-USD. Weekly
                returns of these rungs get fixed ordinal weights in
                labels/confidence_axis.py.
  - 'sector'  — the 11 SPDR sector ETFs. Their weekly cross-sectional
                return dispersion is half of the control axis.
  - 'control' — ^SKEW (Cboe SKEW Index), the other half of the control
                axis.

READ THIS FIRST (data caveats):
  - TOTAL RETURN, NOT PRICE RETURN: history is pulled with
    auto_adjust=True, so 'close' is split- AND dividend-adjusted. This
    matters a lot here rather than being a detail — the ladder's safe
    rungs (IEF, HYG, GLD) derive much of their return from yield. On
    raw price return, the bond rungs would be systematically
    understated and the confidence label would be biased risk-on by
    construction.
  - ^SKEW IS AN INDEX LEVEL, NOT A TRADEABLE PRICE. Its 'close' is the
    index value; no adjustment/dividend concept applies, and its
    "returns" are meaningless — labels/control_axis.py consumes its
    LEVEL (averaged over the realized week), not a return. It is
    stored in the same long table purely for convenience.
  - WHY ^SKEW AND NOT A PUT/CALL RATIO: the control axis originally
    specified Cboe's equity put/call ratio (a transactional measure,
    preferred because it reflects actual trading activity rather than
    options-implied expectations). CONFIRMED DEAD (2026-08-11):
      * Yahoo ticker 'PCCE' is NOT the put/call ratio — it resolves to
        the Polen Capital China Growth ETF, and returns real,
        plausible-looking daily data. Using it blindly would silently
        contaminate the label with an unrelated China equity fund.
        '^PCCE', '^CPCE', '^PCALL', '^PCEALL', '^PCEQ' all return zero
        rows.
      * Cboe's own free CSVs stop at 2019-10-04 (equitypc.csv,
        totalpc.csv, indexpc.csv; equitypcarchive.csv covers
        2003-2012) — they cannot cover this project's 2023+ window at
        all. They also 403 without a browser User-Agent.
      * '^COR3M'/'^COR1M' (implied correlation) return NO DATA on
        Yahoo despite secondary sources claiming otherwise, and
        '^DSPX' only starts 2024-05-22 there (not the backtested
        2014+ series S&P documents) — too short without cutting label
        history.
    ^SKEW was chosen as the fallback: free, reliable, history to 1990,
    and it measures demand for out-of-the-money puts (tail-risk
    hedging), which is the "fear of an outcome you can't control"
    signal the control axis wants. It IS options-implied rather than
    transactional; that's acceptable because the label uses its
    AVERAGE LEVEL DURING the realized week, which describes what
    happened in that window rather than forecasting beyond it.
  - BITCOIN TRADES 24/7, EQUITIES DO NOT. This module deliberately
    stores BTC-USD's raw daily rows INCLUDING weekends/holidays — it
    does not attempt calendar alignment. Aligning BTC to the equity
    trading week (Friday close -> Friday close) is the job of
    labels/confidence_axis.py, so that the raw pull stays a faithful
    record of what the source actually published and the alignment
    rule lives in exactly one place, next to the label logic that
    depends on it.
  - INCEPTION DATES VARY WIDELY and are NOT errors: BTC-USD 2014-09,
    XLC 2018-06, XLRE 2015-10, USMV 2011-10, SPHB 2011-05, HYG
    2007-04, GLD 2004-11, while most SPDR sectors go back to 1998-12
    and ^SKEW to 1990-01. Rows simply don't exist before each ticker's
    inception; downstream code must not read that as missing data.
    The binding constraint on usable label history is BTC-USD (2014-09),
    and on the combined feature+label matrix it is the alternative
    data (~2023-05), not anything here.
  - yfinance IS AN UNOFFICIAL YAHOO SCRAPER, not a supported API — the
    same class of caveat as chart_source.py's kworb.net dependency. It
    can break without notice, and it silently returns an EMPTY frame
    for an unrecognized ticker rather than raising. fetch_market_history()
    therefore treats an empty result as a logged failure for that
    ticker (and keeps going) rather than letting it pass as "no data
    today."
  - Prices are fully re-pullable historical data, so this module is
    NOT part of build_dataset.py's daily cron and its output is
    gitignored — unlike the alternative-data sources, where a missed
    day is gone forever. Re-run it whenever you need fresh prices.

Output: data/market_prices_daily.csv — long format, one row per
(date, ticker), rewritten in full each run (not dated snapshots, and
not appended — same pattern as sentiment_proxies_source.py):
    date, ticker, group, close

Setup:
    pip install yfinance   (already a dependency)
    No API key needed.

    Run standalone (from "Data Pipelining/"): python -m dataCollection.utility.market_source
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from ..paths import DATA_DIR

log = logging.getLogger(__name__)

# Ordered safest -> riskiest. labels/confidence_axis.py assigns the
# fixed ordinal weights; the ORDER here is documentation only, and is
# deliberately not encoded as weights in this module — this file is
# raw collection, not label logic.
LADDER_TICKERS = ["GLD", "IEF", "HYG", "USMV", "SPHB", "BTC-USD"]

SECTOR_TICKERS = [
    "XLB", "XLC", "XLE", "XLF", "XLI", "XLK",
    "XLP", "XLRE", "XLU", "XLV", "XLY",
]

CONTROL_TICKERS = ["^SKEW"]

TICKER_GROUPS = {
    "ladder": LADDER_TICKERS,
    "sector": SECTOR_TICKERS,
    "control": CONTROL_TICKERS,
}

REQUEST_SPACING_SECONDS = 0.4
MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS = 3.0


def _fetch_one(ticker: str, start: str | None) -> pd.DataFrame | None:
    """
    Pulls one ticker's daily adjusted history. Returns None (logged)
    on failure or empty result — yfinance returns an EMPTY frame for
    an unrecognized/dead ticker instead of raising, so "empty" is
    treated as a failure here rather than as a legitimately empty day.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            frame = yf.Ticker(ticker).history(
                start=start,
                period=None if start else "max",
                auto_adjust=True,  # total return — see module docstring
                raise_errors=False,
            )
            if frame is not None and not frame.empty:
                return frame
            log.warning(
                "Ticker %s returned an EMPTY frame (attempt %d/%d) — "
                "unrecognized ticker, or Yahoo hiccup",
                ticker, attempt, MAX_RETRIES,
            )
        except Exception as exc:
            log.warning(
                "Ticker %s failed (attempt %d/%d): %s: %s",
                ticker, attempt, MAX_RETRIES, type(exc).__name__, exc,
            )
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_BACKOFF_SECONDS)
    log.error("Ticker %s: giving up after %d attempts", ticker, MAX_RETRIES)
    return None


def fetch_market_history(start: str | None = None) -> list[dict]:
    """
    Fetches every ticker in TICKER_GROUPS and returns one dict per
    (date, ticker): {date, ticker, group, close}.

    `start` is an optional 'YYYY-MM-DD' lower bound; None pulls each
    ticker's full available history (the default — see the module
    docstring on why varying inception dates are expected, not errors).

    A ticker that fails entirely is logged and OMITTED rather than
    raising, matching this project's convention that a source explains
    why data is missing instead of failing the whole run. Callers that
    require a specific ticker should check the returned coverage.
    """
    rows: list[dict] = []
    for group, tickers in TICKER_GROUPS.items():
        for ticker in tickers:
            frame = _fetch_one(ticker, start)
            time.sleep(REQUEST_SPACING_SECONDS)
            if frame is None:
                continue
            closes = frame["Close"].dropna()
            for ts, close in closes.items():
                rows.append(
                    {
                        # .date() drops yfinance's tz-aware timestamp —
                        # these are daily bars, and keeping the tz would
                        # make joins against the (naive, date-keyed)
                        # feature matrix fragile.
                        "date": ts.date().isoformat(),
                        "ticker": ticker,
                        "group": group,
                        "close": round(float(close), 6),
                    }
                )
            log.info(
                "Ticker %-8s [%-7s] %5d rows  %s -> %s",
                ticker, group, len(closes),
                closes.index.min().date(), closes.index.max().date(),
            )
    return rows


def save_to_csv(items: list[dict], output_dir: str | Path = DATA_DIR) -> str | None:
    """
    Writes the full long table to data/market_prices_daily.csv,
    REWRITTEN in full each run (not appended, not dated) — this is a
    re-pullable historical series, not a daily snapshot.
    """
    if not items:
        log.error("No market rows fetched — nothing written")
        return None

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "market_prices_daily.csv"

    frame = pd.DataFrame(items).sort_values(["ticker", "date"])
    frame.to_csv(out_path, index=False)
    return str(out_path)


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    items = fetch_market_history()
    out_path = save_to_csv(items)
    if out_path is None:
        raise SystemExit(1)

    frame = pd.DataFrame(items)
    expected = {t for group in TICKER_GROUPS.values() for t in group}
    missing = sorted(expected - set(frame["ticker"].unique()))
    log.info("Saved %d rows to %s", len(items), out_path)
    if missing:
        log.error("MISSING tickers (label construction will be incomplete): %s", missing)
    else:
        log.info("All %d tickers present", len(expected))


if __name__ == "__main__":
    main()
