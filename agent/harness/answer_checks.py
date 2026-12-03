"""
Ask the low-level reflection again when its reasoning lacks one of its three
fields. Installed by main.py.

Upstream checks only the answer's top-level fields ("reasoning", "query"), but
prompt/helper.py then reads reasoning["short_term_reasoning"],
["medium_term_reasoning"] and ["long_term_reasoning"]. On 2026-11-13 Qwen named
one "large_term_reasoning", the answer passed the check, and the run crashed on
the next line (PREREGISTRATION.md, 2026-11-13). A missing field now counts like
a missing top-level one: the answer is asked again, at most 3 times, each with a
new seed. Only an answer that would have crashed the run is affected.
finagent/ is not edited.
"""

from __future__ import annotations

import backoff

REASONING_KEYS = ("short_term_reasoning", "medium_term_reasoning", "long_term_reasoning")


def check_reasoning(response_dict: dict) -> None:
    reasoning = response_dict.get("reasoning")
    if not isinstance(reasoning, dict):
        raise KeyError(f"low-level reflection reasoning is not a map: {reasoning!r}")
    missing = [key for key in REASONING_KEYS if key not in reasoning]
    if missing:
        raise KeyError(f"low-level reflection reasoning lacks {missing}; it has {sorted(reasoning)}")


def install() -> None:
    from finagent.prompt.trading.low_level_reflection import LowLevelReflectionTrading

    upstream_response = LowLevelReflectionTrading.get_response_dict

    @backoff.on_exception(backoff.constant, KeyError, max_tries=3, interval=10)
    def get_response_dict(self, provider, model, messages, check_keys=None):
        response_dict, res_html = upstream_response(self, provider=provider, model=model, messages=messages,
                                                    check_keys=check_keys)
        check_reasoning(response_dict)
        return response_dict, res_html

    LowLevelReflectionTrading.get_response_dict = get_response_dict
