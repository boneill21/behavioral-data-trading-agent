"""
Find and prune FinAgent's per-day checkpoints so an interrupted run resumes.

After every trading day main.py's run() saves two things, named after the
NEXT day D (the day the run would process next):

    <run>/memory_records/memory_D/<ASSET>/<kind>/   the long-term memory
    <run>/trading_records/trading_records_D.json    every record before D

Memory is written first and the records file last, so a records file that
parses means the memory beside it was complete. Together they are the whole
state the agent carries between days: the environment is deterministic and
is rebuilt by replaying the recorded actions (main.py --checkpoint_start_date),
and FinAgent's 5-step "recent history" buffers are never read by any prompt
(nothing outside memory/interface.py calls get_recent_history).

latest_checkpoint() returns the newest checkpoint that is complete; a
half-written one (killed mid-save) is skipped in favour of the day before.
prune() keeps only the newest memory snapshots: each one holds the whole
memory, so keeping all of them would grow to gigabytes per run. The trading
records files are small and all kept.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

MEMORY_KINDS = ("market_intelligence", "low_level_reflection", "high_level_reflection")
MEMORY_FILES = ("memory.json", "index.faiss", "index2key.pkl")
KEEP_MEMORY_SNAPSHOTS = 2
_DATED = re.compile(r"^(?:memory|trading_records)_(\d{4}-\d{2}-\d{2})(?:\.json)?$")


def _date(path: Path) -> str | None:
    m = _DATED.match(path.name)
    return m.group(1) if m else None


def _memory_complete(memory_dir: Path, asset: str) -> bool:
    for kind in MEMORY_KINDS:
        folder = memory_dir / asset / kind
        if not all((folder / name).is_file() for name in MEMORY_FILES):
            return False
        try:
            json.loads((folder / "memory.json").read_text())
        except (OSError, ValueError):
            return False
    return True


def latest_checkpoint(run_dir: Path, asset: str) -> tuple[str, Path, Path] | None:
    """(date D, memory dir, records file) of the newest complete checkpoint, or None."""
    records_dir = Path(run_dir) / "trading_records"
    if not records_dir.is_dir():
        return None
    for records in sorted(records_dir.glob("trading_records_*.json"), key=_date, reverse=True):
        day = _date(records)
        if day is None:
            continue
        try:
            dates = json.loads(records.read_text())["date"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        # Records hold days strictly before D; anything else is not a checkpoint.
        if not dates or max(dates) >= day:
            continue
        memory_dir = Path(run_dir) / "memory_records" / f"memory_{day}"
        if _memory_complete(memory_dir, asset):
            return day, memory_dir, records
    return None


def prune(memory_records: Path, keep: int = KEEP_MEMORY_SNAPSHOTS) -> list[Path]:
    """Delete all but the newest `keep` memory snapshots; return what was removed."""
    snapshots = sorted((p for p in Path(memory_records).glob("memory_*") if _date(p)), key=_date)
    removed = snapshots[:-keep] if keep > 0 else snapshots
    for path in removed:
        shutil.rmtree(path, ignore_errors=True)
    return removed
