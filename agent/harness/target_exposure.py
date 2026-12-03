"""
Let the agent size its position: it names the share of the portfolio to hold in
the asset (0, 25, 50, 75 or 100%), not BUY, HOLD or SELL. Installed by main.py.

Upstream's agent is all-in or all-out: BUY spends all its cash, SELL sells every
share. This study departs from that on purpose, in every arm
(PREREGISTRATION.md, 2026-11-04). finagent/ is not edited.

The rules:
- The decision's "action" is a target. A different target trades whole shares at
  this bar's price to reach it, paying the usual cost. Target 100 from flat buys
  exactly what upstream's BUY did, and target 0 sells what its SELL did.
- Repeating the current target never trades, so a position that drifts with the
  price is left alone and pays no cost.
- Each run starts flat, at target 0.
- The records keep upstream's BUY/HOLD/SELL in "action", derived from the trade,
  because the trading chart and its markers read those. The target goes in
  "target_exposure", which is what a resumed run replays.

An answer that is not a target is asked again, like one missing a required field.
"""

from __future__ import annotations

import math

import backoff

TARGETS = (0, 25, 50, 75, 100)
ACTION_MAP = {str(t): t for t in TARGETS}


def parse_target(answer: str) -> str:
    text = str(answer).strip().removesuffix("%").strip()
    if text not in ACTION_MAP:
        raise KeyError(f"not a target exposure: {answer!r}")
    return text


def shares_to_trade(target: int, position: int, cash: float, price: float, cost: float) -> int:
    """Signed whole shares that bring the holding to `target` percent of current value."""
    value = cash + position * price
    wanted = math.floor(target / 100 * value / price / (1 + cost))
    if wanted > position:
        return min(wanted - position, math.floor(cash / price / (1 + cost)))
    return wanted - position


def current_exposure(info: dict) -> float:
    """Percent of the portfolio in the asset, marked at this bar's price."""
    held = info["position"] * info["price"]
    return 100 * held / (info["cash"] + held)


def install() -> None:
    from finagent.environment.trading import EnvironmentTrading
    from finagent.prompt.trading.decision import DecisionTrading

    upstream_init, upstream_reset = EnvironmentTrading.__init__, EnvironmentTrading.reset
    upstream_step = EnvironmentTrading.step
    upstream_response = DecisionTrading.get_response_dict

    def init(self, *args, **kwargs):
        upstream_init(self, *args, **kwargs)
        self.action_map = ACTION_MAP
        self.target_exposure = 0

    def reset(self, *args, **kwargs):
        self.target_exposure = 0
        state, info = upstream_reset(self, *args, **kwargs)
        info["target_exposure"] = 0
        return state, info

    def buy(self, price, amount=0):
        """Upstream's accounting, with `amount` in shares."""
        shares = min(int(amount), self.eval_buy_position(price))
        self.action = "BUY" if shares else "HOLD"
        self.cash -= shares * price * (1 + self.transaction_cost_pct)
        self.position += shares
        self.value = self.current_value(price)

    def sell(self, price, amount=0):
        """Upstream's accounting, with `amount` in shares (negative)."""
        shares = min(abs(int(amount)), self.eval_sell_position())
        self.action = "SELL" if shares else "HOLD"
        self.cash += shares * price * (1 - self.transaction_cost_pct)
        self.position -= shares
        self.value = self.current_value(price)

    def step(self, target: int = 0):
        shares = 0
        if target != self.target_exposure:
            shares = shares_to_trade(target, self.position, self.cash, self.price, self.transaction_cost_pct)
        self.target_exposure = target
        next_state, reward, done, truncated, info = upstream_step(self, shares)
        info["target_exposure"] = target
        return next_state, reward, done, truncated, info

    @backoff.on_exception(backoff.constant, KeyError, max_tries=3, interval=10)
    def get_response_dict(self, provider, model, messages, check_keys=None):
        response_dict, res_html = upstream_response(self, provider=provider, model=model, messages=messages,
                                                    check_keys=check_keys)
        response_dict["action"] = parse_target(response_dict["action"])
        return response_dict, res_html

    EnvironmentTrading.__init__, EnvironmentTrading.reset = init, reset
    EnvironmentTrading.buy, EnvironmentTrading.sell = buy, sell
    EnvironmentTrading.step = step
    DecisionTrading.get_response_dict = get_response_dict
