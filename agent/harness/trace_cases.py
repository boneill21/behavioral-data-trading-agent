"""
Build the case table for the tracing study (paper Section 5).
-------------------------------------------------------------

A case is an executed week in which the target exposure changed. It is GOOD if
the target rose and SPY's log return over the following week was positive, or
the target fell and that return was negative; otherwise it is BAD. A week whose
target did not change is not a case. The opening decision of a run counts as a
change from 0%, which is how the paper's counts were made (336 cases: 185 good,
151 bad; 103 control, 139 data, 94 thesis). main() refuses to write a table that
does not reproduce them.

Each run makes 90 decisions; the last is never executed, so decisions 0..88
are the executed ones, and decision i is judged on ln(price[i+1] / price[i]).

The table is the ONLY place the outcome is stored. Trajectories are keyed by
case_id, an opaque hash, so a file name tells a judge nothing about the arm,
the run, the date or the label.

Usage (from agent/):
    python harness/trace_cases.py \
        --runs workdir/rocco_2026-11-18/trading --out workdir/tracing
Writes cases.csv (one row per case) and weeks.csv (every executed decision,
cases and holds, so prompt development can draw on weeks that are not cases).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

RUN_DIR = re.compile(r"^(?P<asset>[A-Z]+)_(?P<arm>control|data|thesis)_run(?P<run>\d+)$")
EXPECTED = {"cases": 336, "good": 185, "bad": 151,
            "control": 103, "data": 139, "thesis": 94}


def case_id(asset: str, arm: str, run: int, date: str) -> str:
    return hashlib.sha256(f"{asset}|{arm}|{run}|{date}".encode()).hexdigest()[:12]


def run_weeks(records: dict, asset: str, arm: str, run: int) -> list[dict]:
    """One row per executed decision of one run."""
    targets = [int(t) for t in records["target_exposure"]]
    dates, prices = records["date"], records["price"]
    if len(prices) != len(targets) + 1:
        raise ValueError(f"{asset}_{arm}_run{run}: run did not finish")
    rows = []
    for i in range(len(targets) - 1):  # the last decision is never executed
        prev = targets[i - 1] if i else 0
        nxt = math.log(prices[i + 1] / prices[i])
        changed = targets[i] != prev
        good = (targets[i] > prev and nxt > 0) or (targets[i] < prev and nxt < 0)
        rows.append({
            "case_id": case_id(asset, arm, run, dates[i]),
            "asset": asset, "arm": arm, "run": run, "decision": i, "date": dates[i],
            "prev_target": prev, "target": targets[i], "changed": changed,
            "opening": i == 0,
            "direction": "up" if targets[i] > prev else "down" if targets[i] < prev else "none",
            "next_week_log_return": nxt,
            "label": ("good" if good else "bad") if changed else "",
        })
    return rows


def build(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        m = RUN_DIR.match(d.name)
        if not m:
            continue  # training runs carry no run number
        records = json.loads((d / "valid_records.json").read_text())
        rows += run_weeks(records, m["asset"], m["arm"], int(m["run"]))
    return pd.DataFrame(rows)


def counts(weeks: pd.DataFrame) -> dict[str, int]:
    cases = weeks[weeks["changed"]]
    out = {"cases": len(cases), **cases["label"].value_counts().to_dict(),
           **cases["arm"].value_counts().to_dict()}
    return {k: int(out.get(k, 0)) for k in EXPECTED}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    weeks = build(args.runs)
    got = counts(weeks)
    if got != EXPECTED:
        print(f"counts {got} do not match the paper's {EXPECTED}", file=sys.stderr)
        return 1
    if weeks["case_id"].duplicated().any():
        print("case_id collision", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    weeks.to_csv(args.out / "weeks.csv", index=False)
    weeks[weeks["changed"]].drop(columns="changed").to_csv(args.out / "cases.csv", index=False)
    print(f"{len(weeks)} executed decisions, {got['cases']} cases "
          f"({got['good']} good, {got['bad']} bad) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
