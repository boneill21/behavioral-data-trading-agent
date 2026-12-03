"""
Audit the saved evaluation prompts for information from after their decision.
-----------------------------------------------------------------------------

Reads every stored prompt of every evaluation run (5 stages x 90 weeks x 15
runs = 6,750 prompts) and checks, for each one, against the date of the week
it belongs to:

  1. DATES. Every date of the form YYYY-MM-DD in the prompt is on or before the
     decision date. A later date is reported with its context, and classed as
     structural (a price row, or a "Date:" entry for a news item, a reflection or
     a trade) or as free text written by the agent in an earlier week.
  2. FORWARD MOVES. No prompt carries the training-only text that shows the
     price move over the next 1, 4 and 14 weeks, or a price-table row after the
     row marked "(this week)".
  3. THIS WEEK'S NEWS. Every article in the latest-market-intelligence prompt is
     matched, by its cleaned headline and its week, to the raw Alpaca download
     and the selection report; its publication time and its last edit must both
     be at or before the close of the decision week (harness/fetch_news.py).

Usage (from agent/):
    python harness/audit_leakage.py --runs workdir/rocco_2026-11-18/trading
Prints a summary and writes audit_leakage.json next to the runs.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_news import REPORT_DIR, DATASETS, bar_closes, clean  # noqa: E402

RUN_DIR = re.compile(r"^SPY_(control|data|thesis)_run\d+$")
STAGES = ["latest_market_intelligence", "past_market_intelligence", "low_level_reflection",
          "high_level_reflection", "decision"]
ISO = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
STRUCTURAL = re.compile(r"(Date: *|^|\n)$")
# The training template's wording; the agent's own text can say "for the next 4 weeks" freely.
FORWARD = re.compile(r"for the next \d+ weeks, it indicates|from past \d+ weeks to next \d+ weeks")
TABLE_ROW = re.compile(r"^(20\d{2}-\d{2}-\d{2})( \(this week\))? \|", re.M)
NEWS_ITEM = re.compile(r"ID: (\d+)\s*\nHeadline: (.*?)\nContent:")


def prompt_text(stored: dict) -> str:
    parts = []
    for message in stored["message"]:
        content = message["content"]
        parts += [content] if isinstance(content, str) else [p.get("text", "") for p in content]
    return "\n".join(parts)


def news_times() -> dict[tuple[str, str], tuple[pd.Timestamp, pd.Timestamp]]:
    """(week, cleaned headline) -> (published, last edited), for the selected articles."""
    selected = pd.read_csv(REPORT_DIR / "selected_articles.csv", dtype={"id": str})
    raw = {}
    with open(DATASETS / "news" / "raw_alpaca_SPY.jsonl") as fh:
        for line in fh:
            a = json.loads(line)
            raw[str(a["id"])] = a
    out = {}
    for row in selected.itertuples():
        a = raw[row.id]
        out[(row.bar, clean(a["headline"]))] = (pd.Timestamp(a["created_at"]), pd.Timestamp(a["updated_at"]))
    return out


def audit(runs: Path) -> dict:
    times = news_times()
    counts = Counter()
    later, forward, news_problems = [], [], []
    for run in sorted(p for p in runs.iterdir() if RUN_DIR.match(p.name)):
        for stage in STAGES:
            for path in sorted((run / "json" / "valid" / stage).glob("res_*.json")):
                day = path.stem[4:]
                text = prompt_text(json.loads(path.read_text()))
                counts["prompts"] += 1
                for m in ISO.finditer(text):
                    counts["dates"] += 1
                    if m.group(1) > day:
                        before = text[max(0, m.start() - 40):m.start()]
                        kind = "structural" if STRUCTURAL.search(before) else "free text"
                        later.append({"run": run.name, "stage": stage, "week": day, "date": m.group(1),
                                      "kind": kind, "context": text[max(0, m.start() - 120):m.end() + 60]})
                rows = TABLE_ROW.findall(text)
                counts["price_rows"] += len(rows)
                if FORWARD.search(text) or any(d > day for d, _ in rows):
                    forward.append({"run": run.name, "stage": stage, "week": day})
                if stage == "latest_market_intelligence":
                    close = bar_closes(pd.DatetimeIndex([pd.Timestamp(day)]))[0]
                    for _, headline in NEWS_ITEM.findall(text):
                        counts["news_items"] += 1
                        found = times.get((day, headline.strip()))
                        if found is None:
                            news_problems.append({"run": run.name, "week": day, "headline": headline,
                                                  "problem": "not matched to a selected article of this week"})
                        elif found[0] > close or found[1] > close:
                            news_problems.append({"run": run.name, "week": day, "headline": headline,
                                                  "problem": f"published {found[0]}, edited {found[1]}, close {close}"})
    return {"counts": dict(counts), "later_dates": later, "forward_moves": forward,
            "news_problems": news_problems}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--runs", type=Path, required=True)
    args = ap.parse_args()
    result = audit(args.runs)
    (args.runs / "audit_leakage.json").write_text(json.dumps(result, indent=1, default=str))
    c = result["counts"]
    kinds = Counter(x["kind"] for x in result["later_dates"])
    print(f"{c.get('prompts', 0)} prompts, {c.get('dates', 0)} dates, {c.get('price_rows', 0)} price rows, "
          f"{c.get('news_items', 0)} news items of the decision week")
    print(f"dates after the decision: {len(result['later_dates'])} {dict(kinds)}")
    print(f"prompts with forward moves: {len(result['forward_moves'])}")
    print(f"news items not matched or after the close: {len(result['news_problems'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
