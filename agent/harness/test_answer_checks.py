"""
Checks of harness/answer_checks.py: a low-level reflection missing a reasoning
field is asked again, and a complete one passes untouched. Offline.

Run from agent/:  .venv/bin/python harness/test_answer_checks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT))

from finagent.prompt.trading.low_level_reflection import LowLevelReflectionTrading  # noqa: E402
from harness.answer_checks import REASONING_KEYS, check_reasoning, install  # noqa: E402

GOOD = {"reasoning": {key: "text" for key in REASONING_KEYS}, "query": "q"}
SLIP = {"reasoning": {"short_term_reasoning": "a", "medium_term_reasoning": "b",
                      "large_term_reasoning": "c"}, "query": "q"}


def raises_key_error(response: dict) -> bool:
    try:
        check_reasoning(response)
    except KeyError:
        return True
    return False


def test_complete_reasoning_passes():
    assert not raises_key_error(GOOD)


def test_misnamed_field_is_caught():
    # The answer that stopped thesis run 1 on 2026-11-13.
    assert raises_key_error(SLIP)


def test_reasoning_that_is_not_a_map_is_caught():
    assert raises_key_error({"reasoning": "one string", "query": "q"})


def test_installed_check_asks_again():
    answers = iter([SLIP, GOOD])
    calls = []

    def upstream(self, provider, model, messages, check_keys=None):
        calls.append(1)
        return next(answers), "<html>"

    LowLevelReflectionTrading.get_response_dict = upstream
    install()
    import backoff._sync
    sleep, backoff._sync.time.sleep = backoff._sync.time.sleep, lambda s: None  # skip the 10 s wait
    try:
        response, _ = LowLevelReflectionTrading.get_response_dict(None, provider=None, model="rocco",
                                                                   messages=[])
    finally:
        backoff._sync.time.sleep = sleep
    assert response is GOOD and len(calls) == 2


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} passed")
