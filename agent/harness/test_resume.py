"""
Tests for checkpoint/resume. Run from agent/:  .venv/bin/python harness/test_resume.py
(pytest-compatible, but pytest is not required.)

The unit tests check harness/checkpoints.py on hand-built folders. The end-to-end
test runs the real main.py through harness/run_arm.py twice, with the offline
stand-in model (harness/offline_provider.py, no network, no cost):

  straight   one arm, trained and evaluated without interruption
  resumed    the same arm, crashed partway through training, then partway
             through evaluation, and resumed both times by re-running run_arm

The offline model's target exposure is a hash of the whole prompt, so any
difference in the state the agent carries across a resume (memory retrieved,
earlier records, portfolio) changes later decisions. The two runs must end
with identical records and identical memory. It renders real charts, so it
needs Chrome and takes a few minutes; it is skipped if the datasets are absent.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoints as ck  # noqa: E402

AGENT = Path(__file__).resolve().parents[1]
ASSET = "SPY"
PATH_FIELDS = ("kline_path", "trading_path")  # differ only by run folder
OPTIONS = [  # weekly bars: about 12 steps each
    "provider.type=OfflineTestProvider",
    "dataset.news_path=datasets/weekly/news_stub",
    "train_environment.start_date=2024-01-05", "train_environment.end_date=2024-03-29",
    "valid_environment.start_date=2025-02-07", "valid_environment.end_date=2025-05-02",
]
SHORT_WINDOWS = [  # about four steps each
    "train_environment.end_date=2024-01-26", "valid_environment.end_date=2025-02-28",
]


def make_checkpoint(run: Path, day: str, record_dates: list[str], complete: bool = True) -> None:
    for kind in ck.MEMORY_KINDS:
        folder = run / "memory_records" / f"memory_{day}" / ASSET / kind
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "memory.json").write_text("{}")
        (folder / "index.faiss").write_bytes(b"x")
        if complete or kind != "high_level_reflection":
            (folder / "index2key.pkl").write_bytes(b"x")
    records = run / "trading_records"
    records.mkdir(exist_ok=True)
    (records / f"trading_records_{day}.json").write_text(json.dumps({"date": record_dates}))


def test_latest_checkpoint_picks_the_newest_complete_one():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        assert ck.latest_checkpoint(run, ASSET) is None
        make_checkpoint(run, "2023-11-02", ["2023-11-01"])
        make_checkpoint(run, "2023-11-03", ["2023-11-01", "2023-11-02"])
        # Killed while saving memory for 11-06: its records file never appeared.
        make_checkpoint(run, "2023-11-06", ["2023-11-01", "2023-11-02", "2023-11-03"], complete=False)
        day, memory, records = ck.latest_checkpoint(run, ASSET)
        assert day == "2023-11-03", day
        assert memory.name == "memory_2023-11-03" and records.name == "trading_records_2023-11-03.json"
        # Killed while writing the records file: it does not parse.
        (records.parent / "trading_records_2023-11-03.json").write_text('{"date": ["2023-11')
        assert ck.latest_checkpoint(run, ASSET)[0] == "2023-11-02"


def test_records_must_end_before_the_checkpoint_day():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        make_checkpoint(run, "2023-11-03", ["2023-11-01", "2023-11-03"])
        assert ck.latest_checkpoint(run, ASSET) is None


def test_prune_keeps_the_newest_snapshots():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        for day in ("2023-11-02", "2023-11-03", "2023-11-06", "2023-11-07"):
            make_checkpoint(run, day, ["2023-11-01"])
        removed = ck.prune(run / "memory_records")
        assert [p.name for p in removed] == ["memory_2023-11-02", "memory_2023-11-03"]
        assert sorted(p.name for p in (run / "memory_records").iterdir()) == \
            ["memory_2023-11-06", "memory_2023-11-07"]
        assert len(list((run / "trading_records").iterdir())) == 4  # records are all kept


def test_memories_added_in_the_same_second_all_survive():
    sys.path.insert(0, str(AGENT))
    from finagent.memory.basic_memory import BasicMemory
    import memory_fix

    class Store:
        keys: list = []
        def add_embeddings(self, keys, embeddings):
            self.keys.extend(keys)

    memory_fix.install()
    memory = BasicMemory(memory_path="unused", vectorstore=Store())
    for i in range(5):  # one step's news items, well inside one second
        memory.add({"id": i, "embedding": [0.0]}, embedding_key="embedding")
    assert [memory.memory[k]["id"] for k in sorted(memory.memory)] == list(range(5))
    assert sorted(memory.vectorstore.keys) == sorted(memory.memory)


def run_arm(workdir: Path, *extra: str, expect_failure: bool = False, repeats: int = 1,
            jobs: int = 1) -> str:
    cmd = [sys.executable, "harness/run_arm.py", "--arm", "control", "--repeats", str(repeats),
           "--jobs", str(jobs), "--workdir", str(workdir.relative_to(AGENT)),
           "--cfg-options", *OPTIONS, *extra]
    done = subprocess.run(cmd, cwd=AGENT, capture_output=True, text=True)
    out = done.stdout + done.stderr
    if (done.returncode != 0) != expect_failure:
        raise AssertionError(f"run_arm exit {done.returncode}, expected "
                             f"{'failure' if expect_failure else 'success'}:\n{out[-3000:]}")
    return out


def comparable(path: Path) -> dict:
    records = json.loads(path.read_text())
    return {k: v for k, v in records.items() if k not in PATH_FIELDS}


def memory_contents(memory_dir: Path) -> dict:
    """Entries in insertion order. Their keys are wall-clock write times, and the
    chart paths contain the run folder; both differ between any two runs."""
    out = {}
    for kind in ck.MEMORY_KINDS:
        entries = json.loads((memory_dir / ASSET / kind / "memory.json").read_text())
        out[kind] = [{f: v for f, v in entries[k].items() if f not in PATH_FIELDS}
                     for k in sorted(entries)]
    return out


def test_resumed_run_matches_an_uninterrupted_one():
    needed = [AGENT / "datasets" / "weekly" / d / f"{ASSET}.parquet"
              for d in ("price", "guidance", "news_stub")]
    if not all(p.exists() for p in needed):
        print("SKIP  test_resumed_run_matches_an_uninterrupted_one: datasets not built")
        return
    root = Path(tempfile.mkdtemp(prefix="_test_resume_", dir=AGENT / "workdir"))
    try:
        straight, resumed = root / "straight", root / "resumed"
        run_arm(straight)
        train = json.loads((straight / f"{ASSET}_control_train" / "train_records.json").read_text())
        valid = json.loads((straight / f"{ASSET}_control_run1" / "valid_records.json").read_text())
        n_train, n_valid = len(train["action"]), len(valid["action"])

        # Crash in training at decision c1; the resumed process redoes that day
        # and makes the remaining n_train - c1 + 1 decisions, then evaluation
        # (a new process) crashes at decision c2.
        c1 = n_train // 2
        c2 = n_train - c1 + 2
        assert 2 <= c1 and c2 < n_valid, f"windows too short: train {n_train}, valid {n_valid}"
        run_arm(resumed, f"provider.fail_on_decision={c1}", expect_failure=True)
        run_arm(resumed, f"provider.fail_on_decision={c2}", expect_failure=True)
        out = run_arm(resumed)

        train_dir, eval_dir = resumed / f"{ASSET}_control_train", resumed / f"{ASSET}_control_run1"
        assert (train_dir / "run.attempt1.log").exists(), "training was not interrupted"
        assert (eval_dir / "run.attempt1.log").exists(), "evaluation was not interrupted"
        assert "resuming at" in out, "the final run_arm call did not resume"
        assert "load trading records" in (eval_dir / "run.log").read_text()

        for name, a, b in [
            ("train_records", straight / f"{ASSET}_control_train" / "train_records.json",
             train_dir / "train_records.json"),
            ("valid_records", straight / f"{ASSET}_control_run1" / "valid_records.json",
             eval_dir / "valid_records.json"),
        ]:
            assert comparable(a) == comparable(b), f"{name} differ after resume"
        assert memory_contents(straight / f"{ASSET}_control_train" / "memory") == \
            memory_contents(train_dir / "memory"), "final training memory differs"
        assert len(list((eval_dir / "memory_records").iterdir())) <= ck.KEEP_MEMORY_SNAPSHOTS
        actions = set(valid["action"]) | set(train["action"])
        assert len(actions) > 1, f"offline model chose only {actions}; the test would prove little"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_repeats_run_together_match_repeats_run_in_turn():
    needed = [AGENT / "datasets" / "weekly" / d / f"{ASSET}.parquet"
              for d in ("price", "guidance", "news_stub")]
    if not all(p.exists() for p in needed):
        print("SKIP  test_repeats_run_together_match_repeats_run_in_turn: datasets not built")
        return
    root = Path(tempfile.mkdtemp(prefix="_test_jobs_", dir=AGENT / "workdir"))
    try:
        run_arm(root / "in_turn", *SHORT_WINDOWS, repeats=2)
        run_arm(root / "together", *SHORT_WINDOWS, repeats=2, jobs=2)
        for k in (1, 2):
            name = f"{ASSET}_control_run{k}"
            a = comparable(root / "in_turn" / name / "valid_records.json")
            b = comparable(root / "together" / name / "valid_records.json")
            assert a == b, f"repeat {k} differs when run alongside another"
            assert (root / "together" / name / "memory_init").exists()
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}", flush=True)
        except Exception as exc:  # noqa: BLE001 — report every failure, then exit non-zero
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}", flush=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
