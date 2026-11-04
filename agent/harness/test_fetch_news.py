"""
Checks of the pre-registered news rule in harness/fetch_news.py, on made-up
articles. Offline.

Run from agent/:  .venv/bin/python harness/test_fetch_news.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_news import CAP, TEXT_CHARS, clean, news_sha256, select  # noqa: E402

BARS = pd.to_datetime(["2025-06-20", "2025-06-27", "2025-07-03", "2025-07-11", "2025-07-18"])
START, END = "2025-06-27", "2025-07-18"


def article(when: str, headline: str = "A story", content: str = "<p>Body.</p>", edited: str | None = None,
            id: int = 1) -> dict:
    return {"id": str(id), "created_at": when, "updated_at": edited or when, "headline": headline,
            "content": content, "source": "benzinga"}


def pick(*articles) -> pd.DataFrame:
    return select(pd.DataFrame(list(articles)), BARS, START, END)[0]


def bar_of(when: str) -> str:
    return pick(article(when))["timestamp"].iloc[0].strftime("%Y-%m-%d")


def test_close_on_friday_is_the_boundary():
    assert bar_of("2025-07-11T19:59:00Z") == "2025-07-11"  # 15:59 New York
    assert bar_of("2025-07-11T20:00:00Z") == "2025-07-11"
    assert bar_of("2025-07-11T20:01:00Z") == "2025-07-18"
    assert bar_of("2025-07-12T15:00:00Z") == "2025-07-18"


def test_half_day_before_a_holiday_closes_at_one():
    assert bar_of("2025-07-03T16:59:00Z") == "2025-07-03"  # 12:59 New York
    assert bar_of("2025-07-03T17:01:00Z") == "2025-07-11"
    assert bar_of("2025-07-04T14:00:00Z") == "2025-07-11"  # holiday, no bar that day


def test_outside_the_window_is_dropped():
    assert pick(article("2025-06-20T14:00:00Z", id=1), article("2025-06-25T14:00:00Z", id=2))["id"].tolist() == ["2"]
    assert pick(article("2025-07-18T14:00:00Z", id=1), article("2025-07-18T21:00:00Z", id=2))["id"].tolist() == ["1"]


def test_edited_after_the_close_is_dropped():
    kept = pick(article("2025-07-08T14:00:00Z", id=1, edited="2025-07-11T19:00:00Z"),
                article("2025-07-08T15:00:00Z", id=2, edited="2025-07-11T21:00:00Z"))
    assert kept["id"].tolist() == ["1"]


def test_headline_only_is_dropped():
    assert pick(article("2025-07-08T14:00:00Z", content="", id=1), article("2025-07-08T15:00:00Z", content=None, id=2),
                article("2025-07-08T16:00:00Z", content="<p> </p>", id=3), article("2025-07-08T17:00:00Z", id=4)
                )["id"].tolist() == ["4"]


def test_repeated_headline_keeps_the_earliest_within_a_bar():
    kept = pick(article("2025-07-09T14:00:00Z", "Stocks fall", id=2), article("2025-07-08T14:00:00Z", "STOCKS FALL", id=1),
                article("2025-07-15T14:00:00Z", "Stocks fall", id=3))
    assert kept["id"].tolist() == ["1", "3"]


def test_cap_is_evenly_spaced_and_does_not_depend_on_input_order():
    week = [article(f"2025-07-{7 + i // 24:02d}T{i % 24:02d}:00:00Z", f"Story {i}", id=i) for i in range(100)]
    first, second = pick(*week), pick(*reversed(week))
    assert first["id"].tolist() == [str(i * 5) for i in range(CAP)]
    assert first["id"].tolist() == second["id"].tolist()
    assert news_sha256(first) == news_sha256(second)


def test_at_or_below_the_cap_keeps_everything():
    week = [article(f"2025-07-08T{i:02d}:00:00Z", f"Story {i}", id=i) for i in range(CAP)]
    assert len(pick(*week)) == CAP


def test_text_is_plain_and_cut():
    assert clean("<p>S&amp;P 500 <b>up</b></p>\n<script>x()</script><p>today</p>") == "S&P 500 up today"
    long = pick(article("2025-07-08T14:00:00Z", content="<p>" + "x" * (TEXT_CHARS + 50) + "</p>"))
    assert long["text"].str.len().iloc[0] == TEXT_CHARS


def test_hash_sees_any_change_of_text():
    one = pick(article("2025-07-08T14:00:00Z"))
    two = pick(article("2025-07-08T14:00:00Z", content="<p>Other.</p>"))
    assert news_sha256(one) != news_sha256(two)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} passed")
