"""
Summarize the judge's labels for the tracing study (paper Section 5).
---------------------------------------------------------------------

Carries out the analysis pre-registered on 2026-12-03 (PREREGISTRATION.md), on
the pass-1 answers unless stated:

  1. MAIN. In the data and thesis arms, the share of good cases and of bad
     cases whose mood_role is decisive or contributing, and good minus bad,
     with a 95% interval from a bootstrap that resamples runs within the arm,
     then cases within each drawn run (10,000 draws, seed 20261203; one
     generator, data arm first). A draw with no good or no bad case has no
     difference; such draws are left out and counted.
  2. CONTROL CHECK. Control cases whose mood_role is anything but
     not_mentioned, or that cite any mood signal, are written to
     control_flags.csv to be read; the agent can write about mood it read in
     the news, so a flag is not a judge error until it has been read. A reading
     saved as control_reading.csv (columns case_id, verdict) is tallied.
  3. DESCRIPTIVE. mood_role and primary_driver by arm and label; the share of
     cases citing each signal by arm and label; mood_agrees_with_change by
     label in the mood arms; and, in the thesis arm, how often the reasoning
     cites the map quadrant or credits the map as its primary driver.
  4. STABILITY. Cohen's kappa of passes 1 and 2 on mood_role and on
     primary_driver, over the cases with an accepted answer in both.
  5. AGREEMENT WITH THE PERSON. Cohen's kappa of the blind human labels and the
     pass-1 answers on mood_role, over the subset. Review rows (labels changed
     after seeing the judge) are counted, not used.

A case with no accepted answer is reported as unlabeled and left out. All of
this describes what the written reasoning credits, not what caused a decision.

The labels by hand must be blind to the judge, so nothing is computed until
every case in human_subset.txt has a blind label. --before-labels runs steps
1-4 anyway, for checking the script; whoever is labeling should not read it.

Usage (from agent/):
    python harness/trace_analysis.py --dir workdir/tracing
Writes analysis.json and control_flags.csv into --dir.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace_judge as tj  # noqa: E402

SEED, DRAWS = 20261203, 10_000
ARMS, MOOD_ARMS = ["control", "data", "thesis"], ["data", "thesis"]
USED = {"decisive", "contributing"}
FIELDS = ["mood_role", "mood_reading", "mood_agrees_with_change", "primary_driver",
          "signals_cited", "evidence", "rationale"]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def answers(log: Path, pass_no: int) -> dict[str, dict]:
    """The accepted answer of each case for one pass (the last, if there are several)."""
    return {r["case_id"]: r["answer"] for r in read_jsonl(log)
            if r["pass"] == pass_no and r["problem"] is None}


def judged(cases: pd.DataFrame, ans: dict[str, dict]) -> pd.DataFrame:
    """The cases with an accepted answer, with the answer's fields as columns."""
    got = cases[cases["case_id"].isin(ans)].copy()
    for key in FIELDS:
        got[key] = [ans[c][key] for c in got["case_id"]]
    got["mood_used"] = got["mood_role"].isin(USED)
    return got


def cohen_kappa(a, b) -> float:
    a, b = pd.Series(list(a)), pd.Series(list(b))
    if len(a) == 0:
        return math.nan
    agree = (a.to_numpy() == b.to_numpy()).mean()
    pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)
    chance = sum(pa.get(c, 0.0) * pb.get(c, 0.0) for c in set(a) | set(b))
    return math.nan if chance == 1 else (agree - chance) / (1 - chance)


def share_gap(arm: pd.DataFrame, draws: int, rng: np.random.Generator) -> dict:
    """Share of good and of bad cases with mood decisive or contributing, and the gap."""
    good, used = (arm["label"] == "good").to_numpy(), arm["mood_used"].to_numpy()

    def gap(idx: np.ndarray) -> tuple[float, float]:
        g, b = used[idx][good[idx]], used[idx][~good[idx]]
        return (g.mean() if len(g) else math.nan), (b.mean() if len(b) else math.nan)

    runs = [np.flatnonzero(arm["run"].to_numpy() == r) for r in sorted(arm["run"].unique())]
    share_good, share_bad = gap(np.arange(len(arm)))
    boot = np.empty(draws)
    for d in range(draws):
        drawn = [runs[k] for k in rng.integers(0, len(runs), len(runs))]
        g, b = gap(np.concatenate([r[rng.integers(0, len(r), len(r))] for r in drawn]))
        boot[d] = g - b
    kept = boot[~np.isnan(boot)]
    lo, hi = np.percentile(kept, [2.5, 97.5])
    return {"good_cases": int(good.sum()), "bad_cases": int((~good).sum()),
            "share_good_pct": 100 * share_good, "share_bad_pct": 100 * share_bad,
            "gap_pp": 100 * (share_good - share_bad), "ci_low": 100 * lo, "ci_high": 100 * hi,
            "draws_left_out": int(draws - len(kept))}


def by_cell(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Percent of each (arm, label) cell's cases taking each value of column, and n."""
    table = pd.crosstab([df["arm"], df["label"]], df[column], normalize="index") * 100
    return table.assign(n=df.groupby(["arm", "label"]).size())


def signal_shares(df: pd.DataFrame) -> pd.DataFrame:
    cited = pd.DataFrame([{s: s in sig for s in tj.MOOD_ITEMS} for sig in df["signals_cited"]],
                         index=df.index)
    table = df[["arm", "label"]].join(cited).groupby(["arm", "label"]).mean() * 100
    return table.loc[:, table.any()].assign(n=df.groupby(["arm", "label"]).size())


def control_flags(df: pd.DataFrame) -> pd.DataFrame:
    control = df[df["arm"] == "control"]
    flagged = control[(control["mood_role"] != "not_mentioned")
                      | (control["signals_cited"].str.len() > 0)]
    return pd.DataFrame({"case_id": flagged["case_id"], "mood_role": flagged["mood_role"],
                         "mood_reading": flagged["mood_reading"],
                         "primary_driver": flagged["primary_driver"],
                         "signals_cited": flagged["signals_cited"].str.join(", "),
                         "evidence": flagged["evidence"].str.join(" | "),
                         "rationale": flagged["rationale"], "verdict": ""})


def thesis_map(df: pd.DataFrame) -> dict:
    thesis = df[df["arm"] == "thesis"]
    return {label: {"n": len(g),
                    "cites_map_quadrant_pct": 100 * g["signals_cited"].map(
                        lambda s: "map_quadrant" in s).mean(),
                    "map_primary_driver_pct": 100 * (g["primary_driver"] == "confidence_map").mean()}
            for label, g in thesis.groupby("label")}


def blind_labels(work: Path) -> tuple[list[str], dict[str, dict], list[dict]]:
    subset = (work / "human_subset.txt").read_text().split()
    rows = read_jsonl(work / "human_labels.jsonl")
    blind: dict[str, dict] = {}
    for r in rows:
        if r["stage"] == "blind" and r["case_id"] in subset:
            blind.setdefault(r["case_id"], r["fields"])
    return subset, blind, [r for r in rows if r["stage"] == "review"]


def _cells(table: pd.DataFrame) -> dict:
    return {" ".join(map(str, k)): {c: float(v) for c, v in row.items()}
            for k, row in table.iterrows()}


def analyse(work: Path, draws: int = DRAWS, seed: int = SEED,
            before_labels: bool = False) -> tuple[dict, pd.DataFrame]:
    subset, blind, reviews = blind_labels(work)
    missing = [c for c in subset if c not in blind]
    if missing and not before_labels:
        raise SystemExit(f"{len(missing)} of {len(subset)} subset cases have no blind label yet; "
                         "label them first (harness/trace_label.py), or pass --before-labels")
    cases = pd.read_csv(work / "cases.csv")
    log = work / "judge" / "judge_calls.jsonl"
    first, second = answers(log, 1), answers(log, 2)
    df = judged(cases, first)
    rng = np.random.default_rng(seed)

    main_result = {arm: share_gap(df[df["arm"] == arm], draws, rng) for arm in MOOD_ARMS}

    flags = control_flags(df)
    control = {"cases": int((df["arm"] == "control").sum()), "flagged": len(flags)}
    reading_file = work / "control_reading.csv"
    if reading_file.exists():
        reading = pd.read_csv(reading_file).set_index("case_id")["verdict"]
        read = flags["case_id"].map(reading).dropna()
        control["verdicts"] = read.value_counts().to_dict()
        control["unread"] = int(len(flags) - len(read))

    both = sorted(set(first) & set(second) & set(cases["case_id"]))
    stability = {"cases": len(both)}
    for key in ("mood_role", "primary_driver"):
        a, b = [first[c][key] for c in both], [second[c][key] for c in both]
        stability[key] = {"kappa": cohen_kappa(a, b),
                          "agreement_pct": 100 * float(np.mean([x == y for x, y in zip(a, b)]))}

    out = {
        "pass1_labeled": len(df), "cases": len(cases),
        "unlabeled": cases.loc[~cases["case_id"].isin(first), ["case_id", "arm", "label"]]
                          .to_dict("records"),
        "main": main_result,
        "control_check": control,
        "mood_role": _cells(by_cell(df, "mood_role")),
        "primary_driver": _cells(by_cell(df, "primary_driver")),
        "signals_cited": _cells(signal_shares(df)),
        "mood_agrees_with_change": _cells(by_cell(df[df["arm"].isin(MOOD_ARMS)],
                                                  "mood_agrees_with_change")),
        "thesis_map": thesis_map(df),
        "stability": stability,
    }
    if not missing:
        pairs = [(blind[c]["mood_role"], first[c]["mood_role"]) for c in subset if c in first]
        out["human_agreement"] = {
            "cases": len(pairs),
            "mood_role_kappa": cohen_kappa([h for h, _ in pairs], [j for _, j in pairs]),
            "mood_role_agreement_pct": 100 * float(np.mean([h == j for h, j in pairs])),
            "reviewed": len(reviews), "changed_after_review": sum(bool(r.get("changed"))
                                                                  for r in reviews)}
    return out, flags


def _print_cells(title: str, cells: dict) -> None:
    print(f"\n{title} (% of the cell's cases)")
    print(pd.DataFrame(cells).T.fillna(0).round(1).to_string())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dir", type=Path, required=True, help="the tracing folder")
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--before-labels", action="store_true",
                    help="run without the human labels (skips step 5)")
    args = ap.parse_args()
    out, flags = analyse(args.dir, args.draws, before_labels=args.before_labels)
    (args.dir / "analysis.json").write_text(json.dumps(out, indent=2, default=float))
    flags.to_csv(args.dir / "control_flags.csv", index=False)

    print(f"{out['pass1_labeled']} of {out['cases']} cases labeled in pass 1; "
          f"unlabeled: {[u['case_id'] for u in out['unlabeled']] or 'none'}")
    print("\n1. Mood decisive or contributing (%), good minus bad (pp), 95% interval")
    for arm, m in out["main"].items():
        print(f"  {arm:7} good {m['share_good_pct']:5.1f} (n {m['good_cases']})  "
              f"bad {m['share_bad_pct']:5.1f} (n {m['bad_cases']})  "
              f"gap {m['gap_pp']:+5.1f} [{m['ci_low']:+.1f}, {m['ci_high']:+.1f}]"
              + (f"  ({m['draws_left_out']} draws left out)" if m["draws_left_out"] else ""))
    c = out["control_check"]
    print(f"\n2. Control cases flagged: {c['flagged']} of {c['cases']} -> control_flags.csv"
          + (f"; read: {c['verdicts']}, unread {c['unread']}" if "verdicts" in c else
             "; not read yet"))
    _print_cells("3. mood_role", out["mood_role"])
    _print_cells("   primary_driver", out["primary_driver"])
    _print_cells("   signals cited", out["signals_cited"])
    _print_cells("   mood agrees with the change (mood arms)", out["mood_agrees_with_change"])
    for label, m in out["thesis_map"].items():
        print(f"   thesis {label}: cites the map quadrant {m['cites_map_quadrant_pct']:.1f}%, "
              f"map as primary driver {m['map_primary_driver_pct']:.1f}% (n {m['n']})")
    s = out["stability"]
    print(f"\n4. Pass 1 vs pass 2 over {s['cases']} cases: "
          + "; ".join(f"{k} kappa {s[k]['kappa']:.2f} ({s[k]['agreement_pct']:.1f}% agree)"
                      for k in ("mood_role", "primary_driver")))
    h = out.get("human_agreement")
    print("\n5. " + (f"Person vs judge on mood_role over {h['cases']} cases: kappa "
                     f"{h['mood_role_kappa']:.2f} ({h['mood_role_agreement_pct']:.1f}% agree); "
                     f"{h['changed_after_review']} of {h['reviewed']} reviewed labels changed"
                     if h else "skipped: the human labels are not finished"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
