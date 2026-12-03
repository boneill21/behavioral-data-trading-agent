"""
Extract the decision trajectory of each tracing case (paper Section 5).
-----------------------------------------------------------------------

For each row of cases.csv (from trace_cases.py) this writes one JSON file,
<out>/trajectories/<case_id>.json, holding what the decision call saw and
wrote:

  decision       the target before and after, e.g. {"prev_target": 50, "target": 75}
  sections       the decision prompt split by evidence: market_intelligence,
                 price_analysis, past_reflections, guidance (the mood block, or
                 "There is no guidance today" in the control arm), strategies,
                 account_state
  instructions   every other prompt part (system prompt, task framing, output
                 format), in order
  thinking       the reasoning the model wrote, from calls.jsonl
  answer         the raw answer of the accepted call, and `parsed`, the fields
                 the harness read from it

WHAT A TRAJECTORY LEAVES OUT
  The arm, the run, the label and the next week's return. They live only in
  cases.csv and in manifest_<into>.csv, which maps each case_id to its source.
  The prompt itself is copied verbatim, so it still carries the decision date
  and the prices; any redaction for the judge is applied when a trajectory is
  rendered for it, not here, so these files stay a faithful record.

LINKING THE PROMPT TO ITS CALL
  The stored prompt (json/valid/decision/res_<date>.json) is linked to its call
  in calls.jsonl by the hash the harness logged, sha256 of
  json.dumps(messages, sort_keys=True). A prompt can have several calls (a
  re-ask, or a call repeated when a run resumed mid-week). The accepted one is
  the call without a problem whose answer matches the stored response; if
  several do, the last is taken. Extraction stops on any case it cannot link.

Usage (from agent/), after trace_cases.py:
    python harness/trace_trajectories.py \
        --runs workdir/rocco_2026-11-18/trading --out workdir/tracing
For weeks that are not cases (prompt development), pass a table of rows from
weeks.csv: --table dev.csv --into dev_trajectories. A row may also name its
run folder (column run_dir, e.g. SPY_data_train) and the split its prompts are
stored under (column split: train or valid), so training weeks can be used.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

SECTIONS = {
    "market_intelligence": "The following are summaries of the latest",
    "price_analysis": "The analysis of price movements provided by your assistant",
    "past_reflections": "As follows are the analysis provided by your assistant about the reflection",
    "guidance": "As follows are the professional investment guidances",
    "strategies": "As follows are the trading strategies",
    "account_state": "As follows is the current state of your trading account",
}
# Text that would tell a reader which run a file came from.
LEAKS = re.compile(r"(control|data|thesis)_(run|train)|workdir|/home/|/scratch/")


def prompt_digest(messages: list) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


def _norm(text: str | None) -> str:
    return re.sub(r"\s+", "", html.unescape(text or ""))


def split_prompt(messages: list) -> tuple[dict[str, str], list[str]]:
    sections: dict[str, str] = {}
    instructions: list[str] = []
    for message in messages:
        content = message["content"]
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
        for part in parts:
            if part.get("type") != "text":
                raise ValueError(f"non-text prompt part: {part.get('type')}")
            text = part["text"]
            names = [n for n, marker in SECTIONS.items() if text.startswith(marker)]
            if len(names) > 1 or (names and names[0] in sections):
                raise ValueError(f"ambiguous or repeated section: {names}")
            if names:
                sections[names[0]] = text
            else:
                instructions.append(text)
    missing = set(SECTIONS) - set(sections)
    if missing:
        raise ValueError(f"prompt lacks sections {sorted(missing)}")
    return sections, instructions


def load_calls(run_dir: Path) -> dict[str, list[dict]]:
    calls: dict[str, list[dict]] = {}
    with open(run_dir / "calls.jsonl") as fh:
        for line in fh:
            call = json.loads(line)
            if call.get("stage") == "DecisionTrading":
                calls.setdefault(call["messages_sha256"], []).append(call)
    return calls


def accepted_call(candidates: list[dict], stored_answer: str) -> dict:
    ok = [c for c in candidates
          if c.get("problem") is None and _norm(c.get("answer")) == _norm(stored_answer)]
    if not ok:
        raise ValueError("no accepted call matches the stored response")
    return ok[-1]


def trajectory(row: pd.Series, run_dir: Path, calls: dict[str, list[dict]]) -> dict:
    split = row.get("split", "valid") if isinstance(row.get("split"), str) else "valid"
    stored = json.loads((run_dir / f"json/{split}/decision" / f"res_{row['date']}.json").read_text())
    digest = prompt_digest(stored["message"])
    call = accepted_call(calls.get(digest, []), stored["res_html"])
    parsed = stored["response_dict"]
    if int(parsed["action"]) != int(row["target"]):
        raise ValueError(f"answer names {parsed['action']}, records hold {row['target']}")
    sections, instructions = split_prompt(stored["message"])
    return {
        "case_id": row["case_id"],
        "prompt_sha256": digest,
        "decision": {"prev_target": int(row["prev_target"]), "target": int(row["target"])},
        "sections": sections,
        "instructions": instructions,
        "thinking": call.get("thinking") or "",
        "answer": call["answer"],
        "parsed": parsed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--table", default="cases.csv",
                    help="rows to extract, in --out (dev.csv for prompt development)")
    ap.add_argument("--into", default="trajectories", help="folder in --out to write to")
    args = ap.parse_args()

    cases = pd.read_csv(args.out / args.table)
    target = args.out / args.into
    target.mkdir(parents=True, exist_ok=True)
    manifest, calls_by_run = [], {}
    for _, row in cases.iterrows():
        name = (row["run_dir"] if isinstance(row.get("run_dir"), str)
                else f"{row['asset']}_{row['arm']}_run{row['run']}")
        run_dir = args.runs / name
        if name not in calls_by_run:
            calls_by_run[name] = load_calls(run_dir)
        try:
            traj = trajectory(row, run_dir, calls_by_run[name])
        except ValueError as err:
            print(f"{row['case_id']} ({name} {row['date']}): {err}", file=sys.stderr)
            return 1
        text = json.dumps(traj, indent=1, ensure_ascii=False)
        if LEAKS.search(text):
            print(f"{row['case_id']}: trajectory names its run: "
                  f"{LEAKS.search(text).group(0)!r}", file=sys.stderr)
            return 1
        path = target / f"{row['case_id']}.json"
        path.write_text(text)
        manifest.append({"case_id": row["case_id"], "source": f"{name}/{row['date']}",
                         "prompt_sha256": traj["prompt_sha256"],
                         "trajectory_sha256": hashlib.sha256(text.encode()).hexdigest(),
                         "chars": len(text)})
    pd.DataFrame(manifest).to_csv(args.out / f"manifest_{args.into}.csv", index=False)
    print(f"{len(manifest)} trajectories -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
