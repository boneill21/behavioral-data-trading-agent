"""
Assert that the treatment and control configs differ ONLY where they are
allowed to.
------------------------------------------------------------------------

The study's entire claim is that the two arms are identical apart from the
presence of behavioural guidance. That invariant is easy to break silently —
edit one config, forget the other, and the measured "effect of behavioural
data" quietly becomes the effect of a different date range or a different
model. This script makes the invariant mechanical.

Run it before every scored experiment. It parses both configs with `ast`
rather than importing them, so it works without mmengine installed and cannot
execute config side effects.

Exit status 0 = arms are comparable. Non-zero = do not run the experiment.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "exp" / "trading"

# `tag` must differ, otherwise the two arms overwrite each other's output.
# `guidance_path` is the treatment itself.
ALLOWED_TOP_LEVEL = {"tag"}
ALLOWED_DATASET_KEYS = {"guidance_path", "tag"}


def top_level_assignments(path: Path) -> dict[str, str]:
    """Map each module-level name to the source text of its value."""
    source = path.read_text()
    tree = ast.parse(source)
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                out[target.id] = ast.get_source_segment(source, node.value) or ""
    return out


def dataset_keys(value_source: str) -> dict[str, str]:
    """Pull the keyword arguments out of a `dict(...)` call's source."""
    call = ast.parse(value_source, mode="eval").body
    if not isinstance(call, ast.Call):
        return {}
    return {
        kw.arg: ast.get_source_segment(value_source, kw.value) or ""
        for kw in call.keywords
        if kw.arg is not None
    }


def compare(treatment: Path, control: Path) -> list[str]:
    a, b = top_level_assignments(treatment), top_level_assignments(control)
    problems: list[str] = []

    for name in sorted(set(a) ^ set(b)):
        problems.append(f"name `{name}` exists in only one arm")

    for name in sorted(set(a) & set(b)):
        if a[name] == b[name]:
            continue
        if name == "dataset":
            da, db = dataset_keys(a[name]), dataset_keys(b[name])
            for key in sorted(set(da) ^ set(db)):
                problems.append(f"dataset key `{key}` exists in only one arm")
            for key in sorted(set(da) & set(db)):
                if da[key] != db[key] and key not in ALLOWED_DATASET_KEYS:
                    problems.append(
                        f"dataset.{key} differs: {da[key]!r} vs {db[key]!r}")
            continue
        if name not in ALLOWED_TOP_LEVEL:
            problems.append(f"`{name}` differs: {a[name]!r} vs {b[name]!r}")

    # The treatment must actually be applied, and the control must actually
    # withhold it — a pair that agrees is not two arms.
    da, db = dataset_keys(a.get("dataset", "")), dataset_keys(b.get("dataset", ""))
    if da.get("guidance_path") in (None, "None"):
        problems.append("treatment arm has no guidance_path — nothing is being tested")
    if db.get("guidance_path") not in ("None",):
        problems.append(
            f"control arm has guidance_path={db.get('guidance_path')!r}; expected None")

    return problems


def main() -> int:
    """With no arguments, each guided arm against control. Or: check_arms.py TREATMENT CONTROL."""
    pairs = ([(sys.argv[1], sys.argv[2])] if len(sys.argv) > 2
             else [("SPY.py", "control_SPY.py"), ("thesis_SPY.py", "control_SPY.py")])
    for treatment, control in pairs:
        treatment, control = CONFIG_DIR / treatment, CONFIG_DIR / control
        for path in (treatment, control):
            if not path.exists():
                print(f"FAIL: {path} not found")
                return 2

        problems = compare(treatment, control)
        if problems:
            print(f"FAIL: {treatment.name} and {control.name} are not comparable:")
            for problem in problems:
                print(f"  - {problem}")
            return 1

        print(f"OK: {treatment.name} and {control.name} differ only in "
              f"guidance_path (and tag). Arms are comparable.")

    if len(sys.argv) <= 2:
        paths = [dataset_keys(top_level_assignments(CONFIG_DIR / name)["dataset"])["guidance_path"]
                 for name in ("SPY.py", "thesis_SPY.py")]
        if paths[0] == paths[1]:
            print(f"FAIL: SPY.py and thesis_SPY.py read the same guidance, {paths[0]}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
