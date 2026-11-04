"""
Check Rocco before a FinAgent run, then size the runs from a pilot's receipts.

1. Probe the server (two model calls, through harness/rocco_provider.py with the
   arm config's provider settings):
       .venv/bin/python harness/pilot_rocco.py
   - what /v1/models and /props report (served model, context length)
   - a text request: thinking returned separately, time, tokens
   - an image request: a JPEG showing a random 4-digit number, sent the way
     FinAgent sends its charts. The model must read the number back. A 400 or
     a wrong number means the served route does not take images, and both
     reflection stages need a text version of their charts first.
   Receipts: workdir/pilot/<backend>_check/calls.jsonl. On Rocco itself add
   --base-url http://127.0.0.1:8000/v1. --route openrouter probes Gemini 3.8
   Flash instead (OPENROUTER_API_KEY; about a cent), checking its catalog entry
   first.

2. A short FinAgent pilot (a few weeks of training and evaluation, one repeat):
       .venv/bin/python harness/run_arm.py --arm control --repeats 1 --workdir workdir/pilot \\
           --cfg-options dataset.news_path=datasets/weekly/news_stub \\
           train_environment.start_date=2024-05-03 train_environment.end_date=2024-06-28 \\
           valid_environment.start_date=2025-02-07 valid_environment.end_date=2025-04-04

3. Summarise its receipts and project the full runs:
       .venv/bin/python harness/pilot_rocco.py --summarize workdir/pilot
   Per stage: calls, re-asks, median and maximum time and tokens, and how close
   the longest answer came to max_tokens. Then the time per weekly step and
   for one arm (53 training + repeats x 91 evaluation steps), one at a time.

4. Measure how much running requests side by side gains, at a given effort:
       .venv/bin/python harness/pilot_rocco.py --speed-test 1,2,4 --effort medium
   For each level n it sends n requests at once and reports total tokens per
   second, which is what decides how many repeats can usefully share the server
   (it is started with --parallel 4). Run it while nothing else is using the
   server. Receipts: workdir/pilot/<backend>_speed_<effort>/calls.jsonl. It uses
   made-up arithmetic tasks, not market data, so it reveals nothing about returns.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import io
import json
import random
import statistics
import sys
import time
from pathlib import Path

AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(AGENT.parent / ".env")  # the repository-root .env, the one main.py finds

from harness.rocco_provider import request_seed  # noqa: E402

TRAIN_STEPS, EVAL_STEPS = 53, 91  # weekly bars in the configs' windows
ANSWER = '<output><string name="answer">ANSWER</string></output>'


def provider_from_config(config: str, base_url: str | None, route: str | None = None):
    from mmengine.config import Config
    from finagent.registry import PROVIDER
    import harness.rocco_provider  # noqa: F401  registers RoccoProvider

    cfg = Config.fromfile(str(AGENT / config))
    settings = dict(cfg.provider)
    if route:
        settings |= dict(cfg.routes[route])
    if base_url:
        settings["base_url"] = base_url
    return PROVIDER.build(settings)


def number_image(number: str) -> str:
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (640, 320), "white")
    ImageDraw.Draw(image).text((60, 70), number, fill="black", font=ImageFont.load_default(size=160))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode()


def ask(provider, label: str, content) -> str | None:
    messages = [{"role": "system", "content": "Answer in the XML format the user gives."},
                {"role": "user", "content": content}]
    started = time.monotonic()
    try:
        answer, info = provider.create_completion(messages, model=provider.model)
    except Exception as exc:  # noqa: BLE001 — report it and go on to the next probe
        print(f"{label}: FAILED {type(exc).__name__}: {exc}")
        return None
    print(f"{label}: {time.monotonic() - started:.1f} s, {info['prompt_tokens']} prompt + "
          f"{info['completion_tokens']} completion tokens (incl. thinking); answer {answer!r}")
    return answer


def probe(args) -> int:
    provider = provider_from_config(args.config, args.base_url, args.route)
    provider.require_vision = False  # this probe reports on images rather than requiring them
    run = AGENT / "workdir" / "pilot" / f"{provider.backend}_check"
    run.mkdir(parents=True, exist_ok=True)
    provider.start_receipts(run)
    server = json.loads((run / "calls.jsonl").read_text().splitlines()[-1])["server"]
    print(f"server: {json.dumps(server)[:600]}")
    print(f"settings: {provider.settings()}")

    text = ask(provider, "text ", "What is 17 * 23? Reply exactly as " + ANSWER)
    number = f"{random.randint(1000, 9999)}"
    image = ask(provider, "image", [
        {"type": "text", "text": "Which number is shown in the image? Reply exactly as " + ANSWER},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{number_image(number)}"}}])

    print(f"\ntext request: {'OK' if text and '391' in text else 'CHECK the answer above'}")
    if image is None:
        print("image request: REJECTED. The served route does not take images.")
    elif number in image:
        print(f"image request: OK, read {number}")
    else:
        print(f"image request: WRONG, the image showed {number}. Images are not being read.")
    print(f"receipts: {run / 'calls.jsonl'}")
    return 0 if text and image and number in image else 1


def speed_task(k: int) -> list[dict]:
    """A small reasoning task, different for each k so none shares a cached prompt."""
    return [{"role": "system", "content": "Answer in the XML format the user gives."},
            {"role": "user", "content": (
                f"A shop sells item A at ${17 + k} and item B at ${29 + k}. A customer has "
                f"${500 + 7 * k} and must buy at least {3 + k % 4} of each. Orders above "
                f"{10 + k % 5} items get {5 + k % 10}% off the whole order. What is the largest "
                f"number of items they can buy, and how many of each? Reply exactly as " + ANSWER)}]


def speed_test(provider, levels: list[int]) -> list[dict]:
    """For each level n: send n requests at once and measure total tokens per second."""
    rows, k = [], 0

    def one(task: int) -> dict:
        messages = speed_task(task)
        digest = hashlib.sha256(json.dumps(messages).encode()).hexdigest()
        started = time.monotonic()
        response = provider.send(messages, request_seed(provider.seed, digest, 0), "speed_test")
        return {"elapsed_s": round(time.monotonic() - started, 3),
                "tokens": response.usage.completion_tokens,
                "finish_reason": response.choices[0].finish_reason}

    for n in levels:
        started = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(one, range(k, k + n)))
        k += n
        wall = time.monotonic() - started
        tokens = sum(r["tokens"] for r in results)
        row = {"event": "speed", "at_once": n, "wall_s": round(wall, 1), "tokens": tokens,
               "tokens_per_s": round(tokens / wall, 1), "requests": results,
               "cut_off": sum(r["finish_reason"] != "stop" for r in results)}
        provider.log(row)
        rows.append(row)
    base = rows[0]["tokens_per_s"]
    print(f"{'at once':>7} {'wall s':>7} {'tokens':>7} {'tokens/s':>9} {'vs first':>9} {'cut off':>8}")
    for r in rows:
        print(f"{r['at_once']:7} {r['wall_s']:7.1f} {r['tokens']:7} {r['tokens_per_s']:9.1f} "
              f"{r['tokens_per_s'] / base:8.2f}x {r['cut_off']:8}")
    return rows


def speed(args) -> int:
    provider = provider_from_config(args.config, args.base_url, args.route)
    provider.require_vision = False  # text only
    if args.effort:
        provider.reasoning_effort = args.effort
    run = AGENT / "workdir" / "pilot" / f"{provider.backend}_speed_{provider.reasoning_effort}"
    run.mkdir(parents=True, exist_ok=True)
    provider.start_receipts(run)
    speed_test(provider, [int(n) for n in args.speed_test.split(",")])
    print(f"receipts: {run / 'calls.jsonl'}")
    return 0


def summarize(args) -> int:
    calls = [json.loads(line) for path in sorted((AGENT / args.summarize).rglob("calls.jsonl"))
             for line in path.read_text().splitlines()]
    starts = [c for c in calls if c["event"] == "start"]
    max_tokens = starts[-1]["settings"]["max_tokens"] if starts else None
    calls = [c for c in calls if c["event"] == "call"]
    if not calls:
        raise SystemExit(f"no model calls in {args.summarize}")
    by_stage: dict[str, list[dict]] = {}
    for c in calls:
        by_stage.setdefault(c["stage"], []).append(c)

    print(f"{'stage':40} {'calls':>5} {'re-asked':>8} {'median s':>8} {'max s':>7} "
          f"{'med out':>7} {'max out':>7} {'med in':>7}")
    per_step = 0.0
    for stage, rows in sorted(by_stage.items()):
        ok = [r for r in rows if r["problem"] is None]
        seconds = [r["elapsed_s"] for r in rows]
        out = [r["usage"].get("completion_tokens", 0) for r in rows]
        inp = [r["usage"].get("prompt_tokens", 0) for r in rows]
        print(f"{stage:40} {len(rows):5} {len(rows) - len(ok):8} {statistics.median(seconds):8.1f} "
              f"{max(seconds):7.1f} {statistics.median(out):7.0f} {max(out):7} {statistics.median(inp):7.0f}")
        # Time per step: every call the stage made, re-asks included, per successful call.
        per_step += sum(seconds) / max(len(ok), 1)
    if max_tokens:
        peak = max(r["usage"].get("completion_tokens", 0) for r in calls)
        print(f"\nlongest answer: {peak} of max_tokens {max_tokens} ({100 * peak / max_tokens:.0f}%)")
    problems = [f"{r['stage']}: {r['problem']}" for r in calls if r["problem"]]
    for p in problems[:10]:
        print(f"problem  {p}")

    arm = TRAIN_STEPS + args.repeats * EVAL_STEPS
    print(f"\nper weekly step: {per_step / 60:.1f} min (one call per stage)")
    print(f"one arm, {TRAIN_STEPS} training + {args.repeats} x {EVAL_STEPS} evaluation steps: "
          f"{arm * per_step / 3600:.0f} h = {arm * per_step / 86400:.1f} days")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--config", default="configs/exp/trading/SPY.py",
                    help="arm config whose provider settings to use")
    ap.add_argument("--base-url", default=None, help="override provider.base_url")
    ap.add_argument("--route", default=None, choices=("rocco", "openrouter"),
                    help="probe this route instead of the config's (e.g. openrouter for Gemini)")
    ap.add_argument("--summarize", default=None, metavar="RUN_FOLDER",
                    help="summarise calls.jsonl under this folder (relative to agent/) instead")
    ap.add_argument("--repeats", type=int, default=5, help="evaluation repeats per arm, for --summarize")
    ap.add_argument("--speed-test", default=None, metavar="LEVELS",
                    help="send this many requests at once, e.g. 1,2,4, and compare total tokens/s")
    ap.add_argument("--effort", default=None, help="reasoning effort for --speed-test")
    args = ap.parse_args()
    if args.speed_test:
        return speed(args)
    return summarize(args) if args.summarize else probe(args)


if __name__ == "__main__":
    sys.exit(main())
