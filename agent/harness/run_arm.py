"""
Run one arm: train once, then evaluate it `--repeats` times from that memory.

    workdir/trading/SPY_<arm>_train/            training only (main.py --no_valid)
        memory/                                 saved once training ends
    workdir/trading/SPY_<arm>_run<k>/           evaluation repeat k
        memory_init/                            a fresh copy of the training memory
        valid_records.json                      what harness/evaluate.py scores

Why train once: training is ~26% of each run's API cost, and 5 separate
trainings per arm would cost 4 more of them. The consequence, pre-registered:
the repeats measure the variability of the EVALUATION period (LLM sampling
given one training history), not variability between training histories.
The repeats differ by seed (`provider.seed=k`, harness/rocco_provider.py).

The long-term memories are saved and reloaded in full; this script checks
that. (FinAgent's 5-step "recent history" buffers are not saved, but no prompt
reads them; see harness/checkpoints.py.)

Every run gets its own tag for the records, memory, plots and dataset, so no
two runs share a folder. Re-running the same command skips finished stages
and RESUMES an unfinished one from its newest complete per-day checkpoint
(harness/checkpoints.py), so a crash or a server outage costs at most the day
in progress. Logs: workdir/trading/<tag>/run.log; the log of each interrupted
attempt is kept as run.attempt<N>.log.

--jobs N evaluates up to N repeats at a time. The Rocco server takes four
requests at once (--parallel 4), and a run makes one request at a time, so keep
the total across everything running at or below four. Three arms side by side at
--jobs 1 each leave one request free; give one arm --jobs 2 to use it. Each repeat
has its own folder, process and Chrome.

Usage (from agent/):
    .venv/bin/python harness/run_arm.py --arm control --jobs 2
    .venv/bin/python harness/run_arm.py --arm data
    .venv/bin/python harness/run_arm.py --arm thesis
Extra config overrides for every stage (e.g. a smoke test's dates):
    ... --cfg-options dataset.news_path=datasets/news_stub train_environment.end_date=...
Keep a pilot or test away from the real runs with --workdir workdir/pilot, and
each model route (the config's `route`) in its own --workdir: a folder made on
one route is never reused or continued on another.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import re
import shutil
import subprocess
import sys
from pathlib import Path

from mmengine.config import Config

from build_guidance import FROZEN_THESIS_SHA256, config_literals, thesis_sha256
from checkpoints import MEMORY_KINDS, latest_checkpoint

AGENT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

ARM_CONFIGS = {
    "control": "configs/exp/trading/control_SPY.py",
    "data": "configs/exp/trading/SPY.py",
    "thesis": "configs/exp/trading/thesis_SPY.py",
}


def tag_options(tag: str) -> list[str]:
    return [f"tag={tag}", f"dataset.tag={tag}", f"memory.tag={tag}", f"plots.tag={tag}"]


def workdir_options(workdir: Path) -> list[str]:
    """The config copies workdir into each component when it is parsed, so set all four."""
    rel = str(workdir.relative_to(AGENT))
    return [f"workdir={rel}", f"dataset.workdir={rel}", f"memory.workdir={rel}", f"plots.workdir={rel}"]


def resume_args(run_dir: Path, asset: str) -> tuple[list[str], dict[str, int] | None]:
    """main.py arguments to continue from the newest checkpoint, and its memory sizes."""
    found = latest_checkpoint(run_dir, asset)
    if found is None:
        return [], None
    day, memory_dir, records = found
    print(f"[{run_dir.name}] resuming at {day} from {memory_dir.relative_to(run_dir)}", flush=True)
    return (["--checkpoint_start_date", day,
             "--memory_path", str(memory_dir.relative_to(AGENT)),
             "--trading_record_path", str(records.relative_to(AGENT))],
            memory_sizes(memory_dir, asset))


def run_main(tag: str, args: list[str], options: list[str], workdir: Path) -> None:
    run_dir = workdir / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / "run.log"
    if log.exists():  # an earlier attempt was interrupted; keep its log
        attempt = 1 + len(list(run_dir.glob("run.attempt*.log")))
        log.rename(run_dir / f"run.attempt{attempt}.log")
    cmd = [PYTHON, "-W", "ignore", "main.py", *args, "--cfg-options", *options]
    print(f"[{tag}] {' '.join(cmd[3:])}\n[{tag}] log: {log}", flush=True)
    with open(log, "w") as out:
        code = subprocess.call(cmd, cwd=AGENT, stdout=out, stderr=subprocess.STDOUT)
    if code != 0:
        raise SystemExit(f"[{tag}] main.py exited {code}; see {log}")


def memory_sizes(memory_dir: Path, asset: str) -> dict[str, int]:
    import json
    return {kind: len(json.loads((memory_dir / asset / kind / "memory.json").read_text()))
            for kind in MEMORY_KINDS}


def check_loaded(log: Path, expected: dict[str, int]) -> None:
    """main.py's memory loader swallows errors, so read what it actually loaded."""
    text = log.read_text()
    if "Failed to load" in text:
        raise SystemExit(f"Memory failed to load; see {log}")
    for kind, n in expected.items():
        m = re.search(rf"{kind}, vecstore length: (\d+)", text)
        if not m or int(m.group(1)) != n:
            raise SystemExit(f"{kind}: expected {n} memories loaded, log shows "
                             f"{m.group(1) if m else 'none'}; see {log}")


def check_same_route(run_dir: Path, provider: dict) -> None:
    """Refuse to reuse or continue a folder made on another model route (config `route`)."""
    saved = run_dir / "config.py"  # main.py dumps the config it ran with
    if not saved.exists():
        return
    made = Config.fromfile(str(saved)).provider
    for key in ("backend", "model", "served_file", "reasoning_effort"):
        if made.get(key) != provider.get(key):
            raise SystemExit(f"{run_dir} was made with provider {key}={made.get(key)!r}, but the "
                             f"config's route has {provider.get(key)!r}. Use another --workdir "
                             f"for this route.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--arm", required=True, choices=sorted(ARM_CONFIGS))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=1, help="evaluation repeats to run at the same time")
    ap.add_argument("--cfg-options", nargs="*", default=[],
                    help="extra key=value overrides applied to every stage")
    ap.add_argument("--workdir", default=None,
                    help="run folder relative to agent/ (default: the config's workdir)")
    args = ap.parse_args()

    if args.arm == "thesis" and "provider.type=OfflineTestProvider" not in args.cfg_options:
        if FROZEN_THESIS_SHA256 is None or thesis_sha256() != FROZEN_THESIS_SHA256:
            raise SystemExit("The thesis text is not the approved one (FROZEN_THESIS_SHA256 in "
                             "harness/build_guidance.py), so this arm cannot run yet.")
    config = ARM_CONFIGS[args.arm]
    cfg = config_literals(AGENT / config)
    asset = cfg["selected_asset"]
    # Not resolved: on Rocco agent/workdir is a symlink to /scratch, and every run
    # path is written relative to agent/.
    workdir = AGENT / (args.workdir or cfg["workdir"])
    extra = workdir_options(workdir) + args.cfg_options
    provider = Config.fromfile(str(AGENT / config)).provider  # `routes` is not a literal

    # 1. Train once.
    train_tag = f"{asset}_{args.arm}_train"
    train_memory = workdir / train_tag / "memory"
    check_same_route(workdir / train_tag, provider)
    if (workdir / train_tag / "train_records.json").exists():
        print(f"[{train_tag}] already trained; reusing it", flush=True)
    else:
        resume, loaded = resume_args(workdir / train_tag, asset)
        run_main(train_tag, ["--config", config, "--if_train", "--no_valid", *resume],
                 tag_options(train_tag) + ["provider.seed=0"] + extra, workdir)
        if loaded is not None:
            check_loaded(workdir / train_tag / "run.log", loaded)
    expected = memory_sizes(train_memory, asset)
    print(f"[{train_tag}] training memory: {expected}", flush=True)
    if not all(expected.values()):
        raise SystemExit(f"Training memory has an empty store: {expected}")

    # 2. Evaluate each repeat from its own copy of that memory.
    def evaluate_repeat(k: int) -> None:
        tag = f"{asset}_{args.arm}_run{k}"
        run_dir = workdir / tag
        check_same_route(run_dir, provider)
        if (run_dir / "valid_records.json").exists():
            print(f"[{tag}] already evaluated; skipping", flush=True)
            return
        resume, loaded = resume_args(run_dir, asset)
        if loaded is None:
            if run_dir.exists():
                shutil.rmtree(run_dir)      # stopped before its first checkpoint: start over
            memory_init = run_dir / "memory_init"
            shutil.copytree(train_memory, memory_init)
            resume, loaded = ["--memory_path", str(memory_init.relative_to(AGENT))], expected
        run_main(tag, ["--config", config, *resume],
                 tag_options(tag) + [f"provider.seed={k}"] + extra, workdir)
        check_loaded(run_dir / "run.log", loaded)
        print(f"[{tag}] done; loaded {loaded}", flush=True)

    # One repeat failing does not stop the others; re-running resumes whatever did not finish.
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(evaluate_repeat, k) for k in range(1, args.repeats + 1)]
    failures = [str(f.exception()) for f in futures if f.exception() is not None]
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
