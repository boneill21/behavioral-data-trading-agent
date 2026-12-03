"""
Ask an LLM judge what drove each traced decision (paper Section 5).
-------------------------------------------------------------------

The judge is Claude, run through the Claude Code CLI in print mode, one fresh
call per trajectory, so that a call sees nothing but the fixed judge prompt
(trace_judge_prompt.txt) and one rendered record:

  --safe-mode            no CLAUDE.md, skills, plugins, hooks or MCP servers
  --tools ""             no tools: the judge cannot read files or the web
  --strict-mcp-config    no MCP servers even if configured elsewhere
  --system-prompt        the judge prompt replaces Claude Code's own
  --json-schema          the answer must fit SCHEMA
  --no-session-persistence, and a call is run from an empty folder

It runs on the CLI's own login (a Claude subscription), not an API key, which
is why --bare (API keys only) is not used.

RENDERING
  render() shows the target before and after, the market intelligence, the
  guidance section (the mood block, or "no guidance"), the strategy signals and
  the account state, then the agent's thinking and its final answer. The price
  analysis and the past reflections are left out by default (--view compact):
  together they are about three quarters of a prompt, and the reasoning names
  what it took from them. Dates of the form YYYY-MM-DD become [date] and the
  years 2022-2027 become [year] everywhere the judge looks. Prices are left in,
  so a judge that knows the market's history could still place a week; the
  prompt tells it not to use that knowledge.

CHECKS ON AN ANSWER
  Every quotation in `evidence` must appear, up to whitespace, in the rendered
  reasoning or final answer. An answer that fails the schema or that check is
  logged with its problem and asked again, up to --tries times.

LOG
  Every call is appended to <out>/judge_calls.jsonl with the case_id, the pass,
  the model, the CLI version, the SHA-256 of the judge prompt and of the
  rendered input, the raw result, the usage the CLI reports, and the problem
  (None when the answer was accepted). A rerun skips the case_ids that already
  have an accepted answer for that pass, so an interrupted batch resumes. A
  failure of the CLI itself, such as a usage limit, stops the batch at once
  instead of being retried on every remaining case.

Usage (from agent/):
    python harness/trace_judge.py --traj workdir/tracing/dev_trajectories \
        --out workdir/tracing/judge_dev --empty <an empty folder> --limit 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROMPT_FILE = Path(__file__).with_name("trace_judge_prompt.txt")
CLAUDE = Path.home() / ".local/bin/claude"
MOOD_ITEMS = ["overall_confidence", "fear_greed", "speculative_asset", "desperation",
              "future_commitment", "escapism", "music_valence", "music_energy",
              "chart_turnover", "news_tone", "sentiment_label", "map_quadrant"]
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["mood_role", "mood_reading", "mood_agrees_with_change", "primary_driver",
                 "signals_cited", "evidence", "rationale"],
    "properties": {
        "mood_role": {"enum": ["decisive", "contributing", "outweighed", "dismissed",
                               "not_mentioned"]},
        "mood_reading": {"enum": ["bullish", "bearish", "neutral", "mixed", "not_applicable"]},
        "mood_agrees_with_change": {"enum": ["yes", "no", "not_applicable"]},
        "primary_driver": {"enum": ["price_technical", "news", "past_reflections",
                                    "strategy_signals", "consumer_mood", "confidence_map",
                                    "portfolio_rules", "other"]},
        "signals_cited": {"type": "array", "items": {"enum": MOOD_ITEMS}, "uniqueItems": True},
        "evidence": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
}
SHOWN = [("market_intelligence", "MARKET INTELLIGENCE"), ("guidance", "GUIDANCE"),
         ("strategies", "STRATEGY SIGNALS"), ("account_state", "ACCOUNT STATE")]
OMITTED = [("price_analysis", "a price analysis"), ("past_reflections", "its past reflections")]
ISO_DATE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
YEAR = re.compile(r"\b202[2-7]\b")


def redact(text: str) -> str:
    return YEAR.sub("[year]", ISO_DATE.sub("[date]", text))


def final_answer(parsed: dict) -> str:
    return (f"Analysis: {parsed.get('analysis', '')}\n\n"
            f"Reasoning: {parsed.get('reasoning', '')}\n\n"
            f"Target exposure: {parsed.get('action', '')}%")


def render(traj: dict, view: str = "compact") -> tuple[str, str]:
    """Return (the full record shown to the judge, the part quotations must come from)."""
    before, after = traj["decision"]["prev_target"], traj["decision"]["target"]
    change = "raised" if after > before else "lowered" if after < before else "left unchanged"
    shown = SHOWN if view == "compact" else SHOWN[:1] + [
        ("price_analysis", "PRICE ANALYSIS"), ("past_reflections", "PAST REFLECTIONS")] + SHOWN[1:]
    parts = [f"DECISION\nTarget exposure before: {before}%. After: {after}% ({change}).",
             "EVIDENCE SHOWN TO THE AGENT"]
    parts += [f"== {title} ==\n{traj['sections'][key].strip()}" for key, title in shown]
    if view == "compact":
        parts.append("(Omitted here: " + " and ".join(
            f"{what} ({len(traj['sections'][key]):,} characters)" for key, what in OMITTED)
            + ". The agent saw both.)")
    reasoning = (f"AGENT'S REASONING (written while thinking)\n{traj['thinking'].strip()}\n\n"
                 f"AGENT'S FINAL ANSWER\n{final_answer(traj['parsed']).strip()}")
    parts.append(reasoning)
    return redact("\n\n".join(parts)), redact(reasoning)


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def check(answer: dict, quotable: str) -> str | None:
    """None if the answer is usable, else the problem."""
    missing = [k for k in SCHEMA["required"] if k not in answer]
    if missing:
        return f"missing fields {missing}"
    for key, spec in SCHEMA["properties"].items():
        if "enum" in spec and answer[key] not in spec["enum"]:
            return f"{key}={answer[key]!r} not allowed"
    if any(s not in MOOD_ITEMS for s in answer["signals_cited"]):
        return "unknown signal"
    haystack = _squash(quotable)
    for quote in answer["evidence"]:
        if _squash(quote.strip("\"' ")) not in haystack:
            return f"quotation not found: {quote[:80]!r}"
    return None


def call_judge(record: str, model: str, effort: str, empty: Path, timeout: int) -> dict:
    cmd = [str(CLAUDE), "-p", "--safe-mode", "--model", model, "--effort", effort,
           "--tools", "", "--strict-mcp-config", "--no-session-persistence",
           "--system-prompt", PROMPT_FILE.read_text(),
           "--json-schema", json.dumps(SCHEMA), "--output-format", "json"]
    done = subprocess.run(cmd, input=record, capture_output=True, text=True,
                          cwd=empty, timeout=timeout)
    if done.returncode != 0:
        return {"is_error": True, "stderr": done.stderr[-2000:], "stdout": done.stdout[-2000:]}
    return json.loads(done.stdout)


def accepted(log: Path, pass_no: int) -> set[str]:
    if not log.exists():
        return set()
    with open(log) as fh:
        rows = [json.loads(line) for line in fh]
    return {r["case_id"] for r in rows if r["pass"] == pass_no and r["problem"] is None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--traj", type=Path, required=True, help="folder of trajectory JSON files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--empty", type=Path, required=True, help="empty folder to run the judge in")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--view", choices=["compact", "full"], default="compact")
    ap.add_argument("--pass", dest="pass_no", type=int, default=1)
    ap.add_argument("--limit", type=int, help="judge at most this many new cases")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    args.empty.mkdir(parents=True, exist_ok=True)
    if any(args.empty.iterdir()):
        print(f"{args.empty} is not empty", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "judge_calls.jsonl"
    done = accepted(log, args.pass_no)
    todo = [p for p in sorted(args.traj.glob("*.json")) if p.stem not in done]
    if args.limit is not None:
        todo = todo[:args.limit]
    version = subprocess.run([str(CLAUDE), "--version"], capture_output=True,
                             text=True).stdout.strip()
    prompt_sha = hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest()

    for path in todo:
        traj = json.loads(path.read_text())
        record, quotable = render(traj, args.view)
        for attempt in range(args.tries):
            start = time.time()
            result = call_judge(record, args.model, args.effort, args.empty, args.timeout)
            answer = result.get("structured_output")
            if result.get("is_error") or not isinstance(answer, dict):
                why = result.get("stderr") or result.get("result") or result.get("stdout")
                problem = f"no structured answer: {str(why).strip()[:300]}"
            else:
                problem = check(answer, quotable)
            entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "case_id": path.stem, "pass": args.pass_no, "attempt": attempt,
                     "model": args.model, "effort": args.effort, "view": args.view,
                     "cli": version, "prompt_sha256": prompt_sha,
                     "input_sha256": hashlib.sha256(record.encode()).hexdigest(),
                     "input_chars": len(record), "elapsed_s": round(time.time() - start, 1),
                     "usage": result.get("usage"), "model_usage": result.get("modelUsage"),
                     "answer": answer, "problem": problem}
            with open(log, "a") as fh:
                fh.write(json.dumps(entry) + "\n")
            print(f"{path.stem} try {attempt}: {problem or answer['mood_role'] + ' / ' + answer['primary_driver']}")
            if problem is None:
                break
            if result.get("is_error"):
                # A failure of the CLI itself (a usage limit, a lost connection) would
                # repeat on every remaining case, so stop and let a rerun resume here.
                print("the judge call failed; stopping. Rerun the same command to resume.",
                      file=sys.stderr)
                return 2
            if any(args.empty.iterdir()):
                print(f"the judge wrote into {args.empty}; stopping", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
