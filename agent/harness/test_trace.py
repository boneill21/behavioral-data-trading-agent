"""
Tests for harness/trace_cases.py and harness/trace_trajectories.py.
Run from agent/:  python harness/test_trace.py
(pytest-compatible, but pytest is not required.)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace_cases as tc  # noqa: E402
import trace_trajectories as tt  # noqa: E402


def records(targets, prices):
    return {"target_exposure": [str(t) for t in targets], "price": prices,
            "date": [f"2025-01-{d:02d}" for d in range(1, len(prices) + 1)]}


def test_labels_follow_the_next_week():
    # opening up then +; hold; up then -; down then -; down then +; last never executed
    rows = tc.run_weeks(records([50, 50, 75, 25, 0, 100],
                                [100, 101, 102, 101, 100, 101, 99]), "SPY", "data", 1)
    assert len(rows) == 5
    assert [r["label"] for r in rows] == ["good", "", "bad", "good", "bad"]
    assert rows[0]["opening"] and rows[0]["prev_target"] == 0
    assert not rows[1]["changed"] and rows[1]["direction"] == "none"
    assert math.isclose(rows[2]["next_week_log_return"], math.log(101 / 102))


def test_flat_next_week_is_bad_either_way():
    rows = tc.run_weeks(records([50, 25, 50], [100, 100, 100, 100]), "SPY", "data", 1)
    assert [r["label"] for r in rows] == ["bad", "bad"]


def test_case_id_hides_its_source():
    cid = tc.case_id("SPY", "data", 1, "2025-03-14")
    assert len(cid) == 12 and "data" not in cid
    assert cid != tc.case_id("SPY", "control", 1, "2025-03-14")


def prompt(guidance="As follows are the professional investment guidances.\nThere is no guidance today."):
    user = [{"type": "text", "text": text} for text in (
        "You are currently targeting the trading of SPY.",
        "The following are summaries of the latest (i.e., this week) news.",
        "The analysis of price movements provided by your assistant: up.",
        "As follows are the analysis provided by your assistant about the reflection: fine.",
        guidance,
        "As follows are the trading strategies: MACD HOLD.",
        "As follows is the current state of your trading account on 2025-03-14:",
        "You should ONLY return a valid XML object.")]
    return [{"role": "system", "content": "You are an expert trader."},
            {"role": "user", "content": user}]


def test_prompt_splits_into_every_section():
    sections, instructions = tt.split_prompt(prompt())
    assert set(sections) == set(tt.SECTIONS)
    assert sections["guidance"].endswith("no guidance today.")
    assert instructions[0] == "You are an expert trader." and len(instructions) == 3


def test_prompt_missing_a_section_is_refused():
    messages = prompt()
    messages[1]["content"] = [p for p in messages[1]["content"]
                              if not p["text"].startswith("As follows are the trading")]
    try:
        tt.split_prompt(messages)
    except ValueError as err:
        assert "strategies" in str(err)
    else:
        raise AssertionError("missing section accepted")


def test_accepted_call_is_the_last_clean_match():
    stored = "<output>\n<string name='action'>75</string></output>"
    calls = [{"problem": "off menu", "answer": stored, "n": 0},
             {"problem": None, "answer": "<output>35</output>", "n": 1},
             {"problem": None, "answer": "<output><string name='action'>75</string></output>", "n": 2},
             {"problem": None, "answer": stored, "n": 3}]
    assert tt.accepted_call(calls, stored)["n"] == 3
    try:
        tt.accepted_call(calls[:2], stored)
    except ValueError:
        pass
    else:
        raise AssertionError("unmatched answer accepted")


def test_leak_pattern_catches_run_names():
    assert tt.LEAKS.search('"kline_path": "workdir/trading/SPY_data_run1/x.jpeg"')
    assert not tt.LEAKS.search("The data show consumer confidence fell.")


def test_subset_draws_eight_per_cell_in_mixed_order():
    import pandas as pd
    import trace_label as tl
    cases = pd.DataFrame([{"case_id": f"{arm}{label}{k}", "arm": arm, "label": label}
                          for arm in ("control", "data", "thesis")
                          for label in ("good", "bad") for k in range(20)])
    ids = tl.draw_subset(cases)
    assert len(ids) == 48 == len(set(ids)) and ids == tl.draw_subset(cases)
    picked = cases.set_index("case_id").loc[ids]
    assert picked.groupby(["arm", "label"]).size().eq(8).all()
    assert len(set(picked["arm"][:6])) > 1  # not grouped by arm


def test_a_label_needs_every_field():
    import trace_label as tl
    fields = {"mood_role": "dismissed", "mood_reading": "bearish",
              "mood_agrees_with_change": "no", "primary_driver": "news", "signals_cited": []}
    assert tl.valid(fields) is None
    assert "mood_reading" in tl.valid({**fields, "mood_reading": None})
    assert tl.valid({**fields, "signals_cited": ["vibes"]}) == "unknown signal"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} passed")
