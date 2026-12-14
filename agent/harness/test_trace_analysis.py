"""
Tests for harness/trace_analysis.py. Run from agent/:  python harness/test_trace_analysis.py
(pytest-compatible, but pytest is not required.)
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace_analysis as ta  # noqa: E402


def answer(role="not_mentioned", driver="news", signals=()):
    return {"mood_role": role, "mood_reading": "not_applicable",
            "mood_agrees_with_change": "not_applicable", "primary_driver": driver,
            "signals_cited": list(signals), "evidence": ["a quote"], "rationale": "why"}


def workdir(tmp: Path, labeled: bool = True) -> Path:
    """Two runs per arm, two good and two bad cases per run. In the mood arms the
    judge credits mood in every good case and no bad one."""
    cases, calls = [], []
    for arm in ta.ARMS:
        for run in (1, 2):
            for k, label in enumerate(["good", "good", "bad", "bad"]):
                cid = f"{arm}{run}{k}"
                cases.append({"case_id": cid, "arm": arm, "run": run, "label": label})
                a = answer("decisive" if arm != "control" and label == "good" else "not_mentioned")
                calls += [{"case_id": cid, "pass": p, "problem": None, "answer": a} for p in (1, 2)]
    calls[0] = {**calls[0], "answer": answer("contributing")}  # control10, pass 1: flagged
    calls[2] = {**calls[2], "answer": answer(signals=["news_tone"])}  # control11, pass 1: flagged
    calls.append({"case_id": "thesis23", "pass": 2, "problem": "quotation not found",
                  "answer": answer("dismissed")})
    (tmp / "judge").mkdir()
    pd.DataFrame(cases).to_csv(tmp / "cases.csv", index=False)
    (tmp / "judge" / "judge_calls.jsonl").write_text("\n".join(map(json.dumps, calls)) + "\n")
    subset = ["data10", "data12", "thesis20"]
    (tmp / "human_subset.txt").write_text("\n".join(subset) + "\n")
    labels = [{"case_id": c, "stage": "blind", "fields": answer("decisive" if c != "data12"
                                                                 else "not_mentioned")}
              for c in (subset if labeled else subset[:1])]
    (tmp / "human_labels.jsonl").write_text("\n".join(map(json.dumps, labels)) + "\n")
    return tmp


def test_kappa_matches_a_worked_example():
    # 20 yes-yes, 5 yes-no, 10 no-yes, 15 no-no: observed .7, chance .5, kappa .4
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert math.isclose(ta.cohen_kappa(a, b), 0.4)
    assert ta.cohen_kappa(a, a) == 1.0


def test_only_accepted_answers_count():
    with tempfile.TemporaryDirectory() as d:
        log = workdir(Path(d)) / "judge" / "judge_calls.jsonl"
        assert ta.answers(log, 2)["thesis23"]["mood_role"] == "not_mentioned"
        assert len(ta.answers(log, 1)) == 24


def test_a_perfect_split_has_no_spread():
    arm = pd.DataFrame({"run": [1, 1, 2, 2], "label": ["good", "bad", "good", "bad"],
                        "mood_used": [True, False, True, False]})
    m = ta.share_gap(arm, 200, np.random.default_rng(0))
    assert m["gap_pp"] == 100 and m["ci_low"] == m["ci_high"] == 100


def test_refuses_to_run_before_the_blind_labels():
    with tempfile.TemporaryDirectory() as d:
        work = workdir(Path(d), labeled=False)
        try:
            ta.analyse(work, draws=50)
        except SystemExit as stop:
            assert "2 of 3" in str(stop)
        else:
            raise AssertionError("ran before the labels were done")
        out, _ = ta.analyse(work, draws=50, before_labels=True)
        assert "human_agreement" not in out


def test_full_run():
    with tempfile.TemporaryDirectory() as d:
        out, flags = ta.analyse(workdir(Path(d)), draws=200)
    for arm in ta.MOOD_ARMS:
        assert out["main"][arm]["gap_pp"] == 100 and out["main"][arm]["good_cases"] == 4
    assert sorted(flags["case_id"]) == ["control10", "control11"]
    assert out["stability"]["cases"] == 24 and out["stability"]["mood_role"]["kappa"] < 1
    h = out["human_agreement"]
    assert h["cases"] == 3 and h["mood_role_agreement_pct"] == 100
    assert out["thesis_map"]["good"]["n"] == 4


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} passed")
