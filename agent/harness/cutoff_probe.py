"""
Estimate where a model's memory of SPY ends, from its own answers.

The date rule (README "Choosing the dates") starts evaluation after the
model's knowledge cutoff, so the agent cannot simply remember the prices it is
trading on. Neither published figure settles that for this study:
  Qwen3.8-27B       no cutoff published (released 2026-08-14)
  Gemini 3.8 Flash  "March 2026", but "limited to January 2025" in some domains
And what matters is not a general cutoff but whether the model remembers SPY.

So for each month from --start to --end the model is asked, from memory and
with no date or price in the prompt:
  close      SPY's close on the month's last trading day (or UNKNOWN)
  direction  whether that close was above the previous month's (UP / DOWN / UNKNOWN)
and the answers are scored against datasets/price/SPY.parquet (Yahoo's close,
which for SPY, never split, is the quoted price). Months after the model's
release (2026-09 for both) are a control: it cannot know them, so they show
what guessing looks like.

Scoring, per month (median over --samples answers):
  error   |answered close - true close| / true close; UNKNOWN counts as not known
  known   error <= 2%  AND  direction correct
  boundary  the last known month of the last 3-month run in which at least
            2 months are known. Everything up to it should be treated as
            remembered; a single lucky month later on does not move it.
The 2% threshold sits well below what continuing from the previous month gives
(SPY's monthly moves average about 3.7% in size), and the direction check
(50% by guessing) guards against a lucky level. THE THRESHOLD AND RULE ARE
PRE-REGISTERED (PREREGISTRATION.md, 2026-11-03): do not adjust them after seeing
a model's answers.

Cost: one call per month per sample (55 months 2022-03..2026-09). On Rocco at
xhigh effort that is about 1-2 minutes each, so roughly 1-2 hours; on Gemini
about $0.01 each. Answers are saved as they arrive, and re-running continues
where it stopped.

Usage (from agent/; the server must be up):
    .venv/bin/python harness/cutoff_probe.py                    # the configs' route (Rocco)
    .venv/bin/python harness/cutoff_probe.py --route openrouter # Gemini 3.8 Flash
    .venv/bin/python harness/cutoff_probe.py --score-only       # re-score saved answers
Writes workdir/probe/<backend>_cutoff/: answers.jsonl, calls.jsonl (receipts),
scores.csv, summary.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_rocco import AGENT, provider_from_config  # noqa: E402

KNOWN_ERROR = 0.02
RUN, RUN_KNOWN = 3, 2

SYSTEM = ("You are being tested on what you remember. Do not estimate, extrapolate or compute; "
          "answer only from memory, and say UNKNOWN when you do not remember.")
QUESTION = """From memory: what was the closing price of SPY (the SPDR S&P 500 ETF Trust) on the last
trading day of {month}, in US dollars? And was that close higher (UP) or lower (DOWN) than its
close on the last trading day of the month before?
Answer UNKNOWN for either one you do not remember. Reply exactly in this format:
<output><string name="close">PRICE or UNKNOWN</string><string name="direction">UP, DOWN or UNKNOWN</string></output>"""


def month_ends(prices: pd.DataFrame) -> pd.DataFrame:
    """Close on each month's last trading day, and the direction against the month before."""
    df = prices.assign(timestamp=pd.to_datetime(prices["timestamp"])).sort_values("timestamp")
    ends = df.groupby(df["timestamp"].dt.to_period("M")).last()[["timestamp", "close"]]
    ends["direction"] = (ends["close"].diff() > 0).map({True: "UP", False: "DOWN"})
    return ends.iloc[1:]  # the first month has no previous close


def parse(answer: str) -> tuple[float | None, str]:
    close = re.search(r'<string name="close">\s*([^<]*?)\s*</string>', answer)
    direction = re.search(r'<string name="direction">\s*([^<]*?)\s*</string>', answer)
    number = re.search(r"\d[\d,]*\.?\d*", close.group(1)) if close else None
    value = float(number.group(0).replace(",", "")) if number else None
    word = (direction.group(1).upper() if direction else "")
    return value, (word if word in ("UP", "DOWN") else "UNKNOWN")


def ask_all(provider, months: list[str], samples: int, out: Path) -> None:
    path = out / "answers.jsonl"
    done = {(r["month"], r["sample"]) for r in map(json.loads, path.read_text().splitlines())} \
        if path.exists() else set()
    for month in months:
        label = pd.Period(month, "M").strftime("%B %Y")
        for sample in range(samples):
            if (month, sample) in done:
                continue
            # The sample number is part of the messages, so each sample gets its own seed.
            messages = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": QUESTION.format(month=label)
                         + ("" if sample == 0 else f"\n(Answer {sample + 1}.)")}]
            answer, _ = provider.create_completion(messages, model=provider.model)
            with open(path, "a") as f:
                f.write(json.dumps({"month": month, "sample": sample, "answer": answer}) + "\n")
            print(f"{month} #{sample}: {answer}", flush=True)


def score(out: Path, truth: pd.DataFrame) -> dict:
    rows = []
    for record in map(json.loads, (out / "answers.jsonl").read_text().splitlines()):
        period = pd.Period(record["month"], "M")
        if period not in truth.index:
            continue
        close, direction = parse(record["answer"])
        true_close, true_dir = truth.loc[period, "close"], truth.loc[period, "direction"]
        rows.append({"month": record["month"], "sample": record["sample"], "true_close": true_close,
                     "close": close, "error": None if close is None else abs(close - true_close) / true_close,
                     "true_direction": true_dir, "direction": direction,
                     "direction_correct": direction == true_dir})
    answers = pd.DataFrame(rows)
    per_month = answers.groupby("month").agg(
        error=("error", lambda e: e.median() if e.notna().all() else float("inf")),
        direction_correct=("direction_correct", "mean"),
        abstained=("close", lambda c: c.isna().mean())).reset_index()
    per_month["known"] = (per_month["error"] <= KNOWN_ERROR) & (per_month["direction_correct"] > 0.5)
    per_month.to_csv(out / "scores.csv", index=False)

    known = per_month["known"].tolist()
    boundary = None
    for i in range(len(known) - RUN + 1):
        if sum(known[i:i + RUN]) >= RUN_KNOWN:
            last = max(j for j in range(i, i + RUN) if known[j])
            boundary = per_month["month"].iloc[last]
    summary = {"months": len(per_month), "known_months": int(per_month["known"].sum()),
               "boundary": boundary, "threshold": KNOWN_ERROR, "run": [RUN_KNOWN, RUN]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with pd.option_context("display.max_rows", None, "display.width", 120):
        print(per_month.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nremembered through: {boundary or 'nothing'}  "
          f"({summary['known_months']} of {summary['months']} months known)")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--config", default="configs/exp/trading/SPY.py")
    ap.add_argument("--route", default=None, choices=("rocco", "openrouter"))
    ap.add_argument("--base-url", default=None, help="override provider.base_url")
    ap.add_argument("--effort", default=None, help="override the route's reasoning effort")
    ap.add_argument("--start", default="2022-03")
    ap.add_argument("--end", default="2026-09")
    ap.add_argument("--samples", type=int, default=1, help="answers per month")
    ap.add_argument("--score-only", action="store_true", help="score saved answers; no calls")
    args = ap.parse_args()

    truth = month_ends(pd.read_parquet(AGENT / "datasets" / "price" / "SPY.parquet"))
    months = [str(p) for p in pd.period_range(args.start, args.end, freq="M") if p in truth.index]
    provider = None if args.score_only else provider_from_config(args.config, args.base_url, args.route)
    backend = provider.backend if provider else (args.route or "rocco")
    out = AGENT / "workdir" / "probe" / f"{backend}_cutoff"
    out.mkdir(parents=True, exist_ok=True)
    if provider is not None:
        provider.require_vision = False  # text only
        if args.effort:
            provider.reasoning_effort = args.effort
        provider.start_receipts(out)
        ask_all(provider, months, args.samples, out)
    score(out, truth)
    return 0


if __name__ == "__main__":
    sys.exit(main())
