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
The repeats differ by seed (`provider.seed=k`, harness/seeded_provider.py).

Also note: FinAgent's short "recent history" buffer (last 5 steps) is not
saved with memory, so every repeat starts evaluation with it empty. The
long-term memories are saved and reloaded in full; this script checks that.

Every run gets its own tag for the records, memory, plots and dataset, so no
two runs share a folder. Finished stages are skipped, so a crashed arm can be
re-run with the same command. Logs: workdir/trading/<tag>/run.log.

Usage (from agent/):
    .venv/bin/python harness/run_arm.py --arm control
    .venv/bin/python harness/run_arm.py --arm data --repeats 5
Extra config overrides for every stage (e.g. a smoke test's dates):
    ... --cfg-options dataset.news_path=datasets/news_stub train_environment.end_date=...
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

from build_guidance import config_literals

AGENT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

ARM_CONFIGS = {
    "control": "configs/exp/trading/control_SPY.py",
    "data": "configs/exp/trading/SPY.py",
    # "thesis": not built yet (data + Atwater thesis text).
}
MEMORY_KINDS = ("market_intelligence", "low_level_reflection", "high_level_reflection")


def tag_options(tag: str) -> list[str]:
    return [f"tag={tag}", f"dataset.tag={tag}", f"memory.tag={tag}", f"plots.tag={tag}"]


def run_main(tag: str, args: list[str], options: list[str], workdir: Path) -> None:
    run_dir = workdir / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / "run.log"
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--arm", required=True, choices=sorted(ARM_CONFIGS))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--cfg-options", nargs="*", default=[],
                    help="extra key=value overrides applied to every stage")
    args = ap.parse_args()

    config = ARM_CONFIGS[args.arm]
    cfg = config_literals(AGENT / config)
    asset, workdir = cfg["selected_asset"], AGENT / cfg["workdir"]
    extra = args.cfg_options

    # 1. Train once.
    train_tag = f"{asset}_{args.arm}_train"
    train_memory = workdir / train_tag / "memory"
    if (workdir / train_tag / "train_records.json").exists():
        print(f"[{train_tag}] already trained; reusing it", flush=True)
    else:
        run_main(train_tag, ["--config", config, "--if_train", "--no_valid"],
                 tag_options(train_tag) + ["provider.seed=0"] + extra, workdir)
    expected = memory_sizes(train_memory, asset)
    print(f"[{train_tag}] training memory: {expected}", flush=True)
    if not all(expected.values()):
        raise SystemExit(f"Training memory has an empty store: {expected}")

    # 2. Evaluate each repeat from its own copy of that memory.
    for k in range(1, args.repeats + 1):
        tag = f"{asset}_{args.arm}_run{k}"
        run_dir = workdir / tag
        if (run_dir / "valid_records.json").exists():
            print(f"[{tag}] already evaluated; skipping", flush=True)
            continue
        if run_dir.exists():
            shutil.rmtree(run_dir)          # an unfinished repeat restarts cleanly
        memory_init = run_dir / "memory_init"
        shutil.copytree(train_memory, memory_init)
        run_main(tag, ["--config", config,
                       "--memory_path", str(memory_init.relative_to(AGENT))],
                 tag_options(tag) + [f"provider.seed={k}"] + extra, workdir)
        check_loaded(run_dir / "run.log", expected)
        print(f"[{tag}] done; loaded {expected}", flush=True)


if __name__ == "__main__":
    main()
