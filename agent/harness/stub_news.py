"""
Write a PLACEHOLDER news file for smoke tests only:
agent/datasets/news_stub/{ASSET}.parquet.

The scored runs read the frozen news from harness/fetch_news.py. This writes
one clearly labelled placeholder item per trading day instead, so a smoke test
exercises the market-intelligence summaries, memory writes and retrieval end to
end without an Alpaca key.

It is written to `news_stub/`, NOT to `news/`, on purpose. The experiment
configs point at `datasets/news`, so a scored run cannot pick this file up by
accident. A smoke run has to opt in with
`--cfg-options dataset.news_path=datasets/news_stub`.

Run from agent/:  .venv/bin/python harness/stub_news.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

AGENT_ROOT = Path(__file__).resolve().parents[1]
ASSET = "SPY"

TITLE = "Placeholder: no news collected (pipeline smoke test)"
TEXT = ("This is a placeholder item written by harness/stub_news.py. No news "
        "source is connected yet, so there is no market news for today. It "
        "carries no information about the asset.")


def main():
    prices = pd.read_parquet(AGENT_ROOT / "datasets" / "price" / f"{ASSET}.parquet")
    news = pd.DataFrame({
        "timestamp": pd.to_datetime(prices["timestamp"]),
        "type": "placeholder",
        "source": "harness/stub_news.py",
        "title": TITLE,
        "text": TEXT,
    })
    out = AGENT_ROOT / "datasets" / "news_stub" / f"{ASSET}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    news.to_parquet(out, index=False)
    print(f"Wrote {out} ({len(news)} placeholder items)")


if __name__ == "__main__":
    main()
