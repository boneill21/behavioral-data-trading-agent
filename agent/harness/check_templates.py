"""
Stage 0: validate FinAgent's prompt resources offline — no API calls, no cost.
------------------------------------------------------------------------------

Every check below targets a failure that FinAgent does NOT report at runtime.
The prompt machinery swallows these silently and sends the model something
other than what was intended, so a run "works" and the result is quietly wrong.

  WHAT FINAGENT DOES                                  WHAT THIS CHECKS
  $$key$$ with no matching param is left as literal   every placeholder is a key the
    text and sent to the model (helper.text_replace)    code supplies at that step
  one param = None leaves the WHOLE paragraph raw      no placeholder uses a key that
                                                        can be None (sentiment, trading_path)
  $$key$$ inside <p class="text"> is never replaced    placeholders only in
    (only class="placeholder" is)                       <p class="placeholder"> or <img src>
  only the FIRST <p> of the system div is sent         system div has exactly one <p>
  <p>/<img> outside a role= div is dropped             all content sits in a message div
  iframes inside a module are never resolved           modules contain no iframes
  duplicate module basenames: last one wins            basenames are unique
  output tags the parser needs but the prompt          each output format names the keys
    never asks for -> KeyError after 3 retries          its prompt class demands
  valid-mode templates are the ONLY barrier to         valid templates use no *_next_* key
    future prices reaching the model                    and the Kline chart is truncated
  training memory written with hindsight (12 weeks    a gap of at least the hindsight
    in the weekly configs) is retrieved in evaluation   horizon + 1 step before evaluation
  missing echarts.min.js turns every chart into        the asset exists
    "There is no figure" without an error
  a chart that fails to render does the same          main.py installs harness/snapshot_fix
                                                        and refuses a missing chart
  bs4 >= 4.13 deletes an attribute set to None, so    this interpreter's bs4 keeps it
    "no trading chart yet" crashes the first step
  memories added in the same second overwrite        main.py installs harness/memory_fix
    each other (one per news item, per step)
  a stage's `model` overrides the provider's, so      every stage names the provider's model
    one left on a GPT pin goes to the wrong model
  a rebuilt feature matrix rescales past search      the matrix is the frozen snapshot
    values; guidance from it changes the treatment      build_guidance.py names
  news that differs from the frozen selection         the runs' news file is the one
    would change what both arms read                    fetch_news.py names
  a resumed training run saves its final memory      main.py saves to the run's own memory/
    over the checkpoint it loaded from                  and prunes old snapshots each day

Usage (from agent/, with the agent's own interpreter, since the bs4 check tests
the environment that will run the agent):
                      .venv/bin/python harness/check_templates.py
                      .venv/bin/python harness/check_templates.py --show valid/decision
Exit 0 = no FAIL. WARN lines do not fail the check.

Needs only beautifulsoup4, numpy and mmengine (all finagent dependencies).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

AGENT = Path(__file__).resolve().parents[1]
RES = AGENT / "res" / "prompts"
CONFIG_DIR = AGENT / "configs" / "exp" / "trading"
PLACEHOLDER = re.compile(r"\$\$([A-Za-z0-9_]+)\$\$")

STEPS = ("latest_market_intelligence_summary", "past_market_intelligence_summary",
         "low_level_reflection", "high_level_reflection", "decision")

# Keys present in the params dict when each template is rendered, cumulative in
# main.py::run_step order. Sources: main.py (kline_path, trading_path,
# previous_*, trader_preference), prompt/helper.py (prepared_tools_params,
# prepare_*_params) and each prompt/trading/*.py (convert_to_params, run).
# check_key_sources() fails if any key here stops appearing in that code.
_TOOLS = {"kline_path", "kline_text", "guidance", "sentiment", "strategy1", "strategy2", "strategy3",
          "strategy4", "trading_record1", "trading_record2", "trading_record3",
          "trading_record4", "buy_and_hold_record"}
_ASSET = {"date", "asset_name", "asset_type", "asset_symbol", "asset_exchange", "asset_sector",
          "asset_industry", "asset_description"}
_LATEST = _TOOLS | _ASSET | {"latest_market_intelligence"}
_PAST = _LATEST | {"latest_market_intelligence_query", "latest_market_intelligence_summary",
                   "past_market_intelligence"}
_PAST_MOVES = {f"{h}_term_past_{k}" for h in ("short", "medium", "long")
               for k in ("price_movement", "date_range")}
_NEXT_MOVES = {f"{h}_term_next_{k}" for h in ("short", "medium", "long")
               for k in ("price_movement", "date_range")}
_LLR = _PAST | {"past_market_intelligence_summary"} | _PAST_MOVES | _NEXT_MOVES
_HLR = _LLR | {"low_level_reflection_reasoning", "low_level_reflection_query",
               "latest_low_level_reflection", "past_low_level_reflection", "trading_path", "trading_text",
               "previous_date", "previous_action", "previous_reasoning",
               "previous_action_look_back_days", "previous_action_and_reasoning"}
_DECISION = _HLR | {"high_level_reasoning", "high_level_improvement", "high_level_summary",
                    "high_level_query", "latest_high_level_reflection",
                    "past_high_level_reflection", "trader_preference", "asset_price",
                    "asset_cash", "asset_position", "asset_profit", "asset_return",
                    "asset_target_exposure", "asset_current_exposure"}
AVAILABLE = {"latest_market_intelligence_summary": _LATEST,
             "past_market_intelligence_summary": _PAST,
             "low_level_reflection": _LLR,
             "high_level_reflection": _HLR,
             "decision": _DECISION}

# None at render time -> text_replace leaves the whole paragraph unsubstituted.
# prepared_tools_params sets sentiment = None always; main.py sets trading_path
# = None on the first step. Only <img src> tolerates None (to_message falls back
# to "There is no figure as it is trading initialised.").
MAY_BE_NONE = {"sentiment", "trading_path"}

# Output keys each prompt class demands (get_response_dict check_keys), plus
# the nested keys prompt/helper.py reads afterwards without a guard.
REQUIRED_OUTPUT = {
    "latest_market_intelligence_summary": {"summary", "query", "short_term_query",
                                           "medium_term_query", "long_term_query"},
    "past_market_intelligence_summary": {"summary"},
    "low_level_reflection": {"reasoning", "query", "short_term_reasoning",
                             "medium_term_reasoning", "long_term_reasoning"},
    "high_level_reflection": {"reasoning", "improvement", "summary", "query"},
    "decision": {"action", "reasoning"},
}

ASSET_KEYS = ("companyName", "symbol", "exchange", "sector", "industry", "description")


class Report:
    def __init__(self):
        self.fails, self.warns = [], []

    def fail(self, where, msg):
        self.fails.append(f"FAIL  {where}: {msg}")

    def warn(self, where, msg):
        self.warns.append(f"WARN  {where}: {msg}")


def load_modules(report: Report) -> dict[str, BeautifulSoup]:
    """Mirror finagent/asset/base.py::_load_modules, but refuse collisions."""
    modules, seen = {}, {}
    for path in sorted((RES / "module").rglob("*.html")):
        name = path.stem
        if name in seen:
            report.fail("modules", f"basename {name!r} in both {seen[name]} and {path} — "
                        "Asset keeps whichever glob returns last")
        seen[name] = path
        modules[name] = BeautifulSoup(path.read_text(), "html.parser")
    return modules


def resolve(template_path: Path, modules, report: Report, where: str):
    soup = BeautifulSoup(template_path.read_text(), "html.parser")
    used = set()
    for iframe in soup.find_all("iframe"):
        name = iframe.get("name")
        if name not in modules:
            report.fail(where, f"iframe {name!r} has no module file")
            continue
        used.add(name)
        replacement = BeautifulSoup(str(modules[name]), "html.parser")
        if replacement.find("iframe"):
            report.fail(where, f"module {name!r} contains an iframe; nested iframes are "
                        "never resolved and their content is dropped")
        iframe.replace_with(replacement)
    return soup, used


def check_structure(soup, report, where):
    systems = soup.find_all("div", class_="message", role="system")
    users = soup.find_all("div", class_="message", role="user")
    if len(systems) != 1:
        report.fail(where, f"{len(systems)} system message divs (need exactly 1)")
    elif len(systems[0].find_all("p")) != 1:
        report.fail(where, "system div has more than one <p>; only the first is sent")
    if not users:
        report.fail(where, "no user message div")
    for tag in soup.find_all(["p", "img"]):
        if not tag.find_parent("div", class_="message"):
            report.fail(where, f"<{tag.name}> outside any message div is never sent: "
                        f"{tag.get_text()[:60]!r}")


def check_placeholders(soup, step, mode, report, where):
    available = AVAILABLE[step]
    for img in soup.find_all("img"):
        src = img.get("src", "")
        m = re.fullmatch(r"\$\$([A-Za-z0-9_]+)\$\$", src)
        if not m:
            report.fail(where, f"<img src={src!r}> is not a single $$key$$")
        elif m[1] not in available:
            report.fail(where, f"<img src=$${m[1]}$$>: no such param at this step (KeyError)")
    for p in soup.find_all("p"):
        keys = set(PLACEHOLDER.findall(p.get_text()))
        if not keys:
            continue
        is_placeholder = "placeholder" in (p.get("class") or [])
        if not is_placeholder:
            report.fail(where, f"<p class=\"text\"> contains {sorted(keys)}; only "
                        "class=\"placeholder\" paragraphs are substituted, so these reach "
                        "the model literally")
            continue
        for key in sorted(keys - available):
            report.fail(where, f"$${key}$$ is not supplied at this step; it would be sent "
                        "literally")
        for key in sorted(keys & MAY_BE_NONE):
            report.fail(where, f"$${key}$$ can be None, which leaves this entire paragraph "
                        "unsubstituted")
    if mode == "valid":
        all_keys = set(PLACEHOLDER.findall(str(soup)))
        leaked = sorted(k for k in all_keys if "_next_" in k)
        if leaked:
            report.fail(where, f"LOOKAHEAD: evaluation template uses future-price keys {leaked}")


def check_outputs(soup, step, report, where):
    text = soup.get_text()
    named = set(re.findall(r'name="([A-Za-z0-9_]+)"', text))
    for key in sorted(REQUIRED_OUTPUT[step] - named):
        report.fail(where, f"output format never asks for {key!r}, which the parser requires")
    if step == "low_level_reflection":
        for token in sorted(set(re.findall(r"\b(?:short|medium|long)_term_reason\w*", text))):
            if token not in REQUIRED_OUTPUT[step]:
                report.fail(where, f"prompt names {token!r}; the parser reads "
                            "*_term_reasoning, so a model that follows it raises KeyError")


def config_values(path: Path) -> dict:
    tree = ast.parse(path.read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def check_configs(report: Report):
    configs = sorted(p for p in CONFIG_DIR.glob("*.py") if not p.name.startswith("_"))
    if not configs:
        report.fail("configs", f"no experiment configs in {CONFIG_DIR}")
    assets = {}
    for path in (RES / "asset_infos").rglob("*.json"):
        for k, v in json.loads(path.read_text()).items():
            assets.setdefault(k, v)
    for path in configs:
        cfg, where = config_values(path), f"config {path.name}"
        for mode in ("train", "valid"):
            for step in STEPS:
                rel = cfg.get(f"{mode}_{step}_template_path")
                if rel is None:
                    report.fail(where, f"{mode}_{step}_template_path not set")
                elif not rel.startswith(("res/", "./res/")):
                    report.fail(where, f"{rel} must start with res/ (read_resource_file asserts)")
                elif not (AGENT / rel).exists():
                    report.fail(where, f"{rel} does not exist")
                elif mode == "valid" and "/train/" in rel:
                    report.fail(where, f"valid_{step}_template_path points at a TRAIN template")
        trader = cfg.get("trader_preference")
        tpath = RES / "trader" / f"{trader}.txt"
        if not tpath.exists() or not tpath.read_text().strip():
            report.fail(where, f"trader_preference {trader!r}: {tpath.relative_to(AGENT)} "
                        "missing or empty (ASSET.get_trader raises KeyError)")
        symbol = cfg.get("selected_asset")
        info = assets.get(symbol)
        if info is None:
            report.fail(where, f"no asset_infos entry for {symbol!r}")
        else:
            for key in ASSET_KEYS:
                if not str(info.get(key, "")).strip():
                    report.fail(where, f"asset_infos[{symbol!r}] lacks {key!r}")
        check_stage_models(path, report, where)
        mode = cfg.get("chart_mode", "image")
        for stage in ("low_level_reflection", "high_level_reflection"):
            for run in ("train", "valid"):
                rel = str(cfg.get(f"{run}_{stage}_template_path", ""))
                if (mode == "text") != rel.endswith("_text.html"):
                    report.fail(where, f"chart_mode is {mode!r} but {run}_{stage}_template_path is "
                                f"{rel}; a text route would be sent images, or an image route tables")
        # Embargo: training reflections are written with sight of the next
        # long_term_next_date_range trading days, and training Kline charts show
        # them. Those memories are retrieved during evaluation, so the gap must
        # cover the horizon or evaluation opens with knowledge of its own prices.
        horizon = max(int(cfg.get("long_term_next_date_range", 0)),
                      int(cfg.get("look_forward_days", 0)))
        try:
            train_end, valid_start = cfg["train_end_date"], cfg["valid_start_date"]
        except KeyError:
            continue
        if cfg.get("bar") == "week":
            # One step is one weekly bar. The last training bar's hindsight
            # reaches `horizon` bars ahead, so the first evaluation bar must be
            # at least horizon + 1 weeks later, measured in calendar days.
            required = (horizon + 1) * 7
            gap = int((np.datetime64(valid_start) - np.datetime64(train_end)).astype(int))
            unit, ahead = "calendar days", f"{horizon} weeks"
        else:
            # busday_count knows weekends but not exchange holidays, so it can
            # overstate trading days; require two extra days as the holiday margin.
            required = horizon + 2
            gap = int(np.busday_count(train_end, valid_start))
            unit, ahead = "business days", f"{horizon} trading days"
        if gap < required:
            report.fail(where, f"LOOKAHEAD: {gap} {unit} between train_end_date {train_end} "
                        f"and valid_start_date {valid_start}; training memory sees {ahead} "
                        f"ahead, so the gap needs {required}+ {unit}")


def check_stage_models(path: Path, report: Report, where: str):
    """Each stage's `model` overrides the provider's, so they must name the served model."""
    from mmengine.config import Config
    cfg = Config.fromfile(str(path))
    served = cfg.provider.get("model")
    if served is None:
        return
    for step in STEPS:
        if cfg[step].get("model") != served:
            report.fail(where, f"{step} asks for model {cfg[step].get('model')!r} but the provider "
                        f"serves {served!r}; the first {step} call would be refused")


def check_main_and_assets(report: Report):
    main = (AGENT / "main.py").read_text()
    call = re.search(r"plots\.plot_kline\(([^)]*)\)", main)
    if not call or "mode=mode" not in call.group(1):
        report.fail("main.py", "LOOKAHEAD: plots.plot_kline() is called without mode=mode, so "
                    "finagent/plots/kline.py never truncates the chart and evaluation-mode "
                    "Kline images show the next look_forward_days of prices")
    echarts = AGENT / "tools" / "echarts-5.4.3" / "dist" / "echarts.min.js"
    if not echarts.exists():
        report.fail("charts", f"{echarts.relative_to(AGENT)} is missing. PlotsInterface copies "
                    "it before every chart inside try/except, so every chart silently becomes "
                    "'There is no figure'. Not in the upstream release; fetch echarts@5.4.3.")
    if "install_snapshot_fix()" not in main:
        report.fail("main.py", "harness/snapshot_fix is not installed. On macOS the Selenium "
                    "Chrome cannot read ~/Desktop, so every chart fails and is swallowed")
    for plot in ("Kline", "Trading"):
        if f'raise RuntimeError(f"{plot} chart failed to render' not in main:
            report.fail("main.py", f"a failed {plot.lower()} chart is not refused; FinAgent would "
                        "silently send 'There is no figure' instead")
    if "install_memory_fix()" not in main:
        report.fail("main.py", "harness/memory_fix is not installed. FinAgent keys memories by the "
                    "second, so several news items in one step overwrite each other")
    if "install_target_exposure()" not in main:
        report.fail("main.py", "harness/target_exposure is not installed. The decision prompt asks "
                    "for a target exposure, and FinAgent's own action map has none of them")
    if "        memory.save_local()\n" not in main:
        report.fail("main.py", "training must save its final memory to the run's own memory/ "
                    "folder; with memory.save_local(memory_path=cfg.memory_path) a resumed run "
                    "writes it over the checkpoint it loaded, and run_arm.py finds none")
    if "import harness.rocco_provider" not in main or "provider.start_receipts(exp_path)" not in main:
        report.fail("main.py", "harness/rocco_provider is not registered, or its receipts "
                    "(calls.jsonl per run) are not started")
    sys.path.insert(0, str(AGENT / "harness"))
    from build_guidance import FEATURE_MATRIX, FROZEN_MATRIX_COMMIT, FROZEN_MATRIX_SHA256, matrix_sha256
    if matrix_sha256(FEATURE_MATRIX) != FROZEN_MATRIX_SHA256:
        report.fail("data", f"Data Pipelining/data/feature_matrix.csv is not the frozen snapshot "
                    f"from commit {FROZEN_MATRIX_COMMIT}; guidance built from it would carry "
                    "rescaled search values (harness/build_guidance.py)")
    from fetch_news import FROZEN_NEWS_SHA256, news_sha256
    news = AGENT / "datasets" / "weekly" / "news" / "SPY.parquet"
    if not news.exists():
        report.warn("data", f"{news.relative_to(AGENT)} is missing, so a scored run cannot start. "
                    "Run harness/fetch_news.py, then harness/build_weekly.py.")
    elif FROZEN_NEWS_SHA256 is None or news_sha256(pd.read_parquet(news)) != FROZEN_NEWS_SHA256:
        report.fail("data", f"{news.relative_to(AGENT)} is not the frozen news; the arms would "
                    "read a different selection (harness/fetch_news.py)")
    from build_guidance import FROZEN_THESIS_SHA256, THESIS_TEXT, thesis_sha256
    if FROZEN_THESIS_SHA256 is None:
        report.warn("thesis", f"{THESIS_TEXT.relative_to(AGENT)} is not approved yet, so "
                    "run_arm.py refuses --arm thesis (harness/build_guidance.py)")
    elif thesis_sha256() != FROZEN_THESIS_SHA256:
        report.fail("thesis", f"{THESIS_TEXT.relative_to(AGENT)} is not the frozen thesis text")
    if "prune_checkpoints(memory_path)" not in main:
        report.fail("main.py", "daily memory snapshots are not pruned (harness/checkpoints.py); "
                    "each holds the whole memory, so a long run grows to gigabytes")
    # FinAgent deep-copies every module (finagent/asset/base.py::get_module), and
    # it is copied tags whose attributes vanish when set to None.
    probe = deepcopy(BeautifulSoup('<img src="x">', "html.parser")).find("img")
    probe["src"] = None
    if "src" not in probe.attrs:
        import bs4
        report.fail("environment", f"beautifulsoup4 {bs4.__version__} deletes an attribute set "
                    "to None; FinAgent's first step then crashes with KeyError: 'src'. "
                    "Install beautifulsoup4<4.13 (requirements-agent.txt).")


def check_key_sources(report: Report):
    """Every key the AVAILABLE table assumes must still be written by the code."""
    sources = [AGENT / "main.py", AGENT / "finagent" / "prompt" / "helper.py",
               *sorted((AGENT / "finagent" / "prompt" / "trading").glob("*.py"))]
    text = "\n".join(p.read_text() for p in sources)
    for key in sorted(set().union(*AVAILABLE.values())):
        if f'"{key}"' not in text and f"'{key}'" not in text:
            report.fail("key table", f"{key!r} no longer appears in main.py or finagent/prompt; "
                        "update AVAILABLE in this file")


def rendered_text(soup) -> str:
    """Roughly what to_message() sends: each <p> as text, each <img> as its key."""
    parts = []
    for role in ("system", "user"):
        for div in soup.find_all("div", class_="message", role=role):
            parts.append(f"===== {role.upper()} =====")
            for tag in div.find_all(["p", "img"]):
                parts.append(f"[IMAGE {tag.get('src')}]" if tag.name == "img"
                             else tag.get_text(separator="\n").strip())
    return "\n\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--show", metavar="MODE/STEP",
                    help="print the resolved prompt text, e.g. valid/decision")
    args = ap.parse_args(argv)

    report = Report()
    modules = load_modules(report)
    used_modules = set()
    for mode in ("train", "valid"):
        # Each step's template, and its chart_mode = "text" version where there is one.
        for step, suffix in [(step, suffix) for step in STEPS for suffix in ("", "_text")]:
            path = RES / "template" / mode / "trading" / f"{step}{suffix}.html"
            where = f"{mode}/{step}{suffix}"
            if suffix and not path.exists():
                continue
            if not path.exists():
                report.fail(where, f"{path.relative_to(AGENT)} missing")
                continue
            soup, used = resolve(path, modules, report, where)
            used_modules |= used
            check_structure(soup, report, where)
            check_placeholders(soup, step, mode, report, where)
            check_outputs(soup, step, report, where)
            if step == "decision" and "decision_guidance_trading" not in used:
                report.fail(where, "decision_guidance_trading is not included — the treatment "
                            "arm would never show the model its guidance")
            if args.show == where:
                print(rendered_text(soup))
                return 0
    guidance = modules.get("decision_guidance_trading")
    if guidance is not None and "$$guidance$$" not in guidance.get_text():
        report.fail("decision_guidance_trading", "does not contain $$guidance$$")
    for name in sorted(set(modules) - used_modules):
        report.warn("modules", f"{name} is not referenced by any template")
    check_configs(report)
    check_main_and_assets(report)
    check_key_sources(report)

    print(f"Stage 0 — {len(modules)} modules, {len(used_modules)} referenced, "
          f"{2 * len(STEPS)} templates\n")
    for line in report.fails + report.warns:
        print(line)
    print(f"\n{len(report.fails)} FAIL, {len(report.warns)} WARN")
    return 1 if report.fails else 0


if __name__ == "__main__":
    sys.exit(main())
