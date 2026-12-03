# Vendored: FinAgent

`finagent/` in this directory is a verbatim copy of the `finagent/` package from
the TradeMaster repository. It is the reference implementation of Zhang et al.
(2024), "A Multimodal Foundation Agent for Financial Trading" (KDD '24).

| | |
|---|---|
| Upstream | https://github.com/TradeMaster-NTU/TradeMaster |
| Branch | `1.0.0` (the repository's default branch) |
| Pinned commit | `1747cc18db3fe2639af12defc80e138c51a625c0` |
| Commit date | 2025-06-04 |
| Licence | Apache-2.0 (see upstream `LICENSE`) |
| Files copied | `finagent/` (65 `.py` files, ~460 KB) |

## Why vendored rather than a submodule or a pip install

1. **It is not installable.** Upstream `setup.py` declares
   `packages=find_packages(include=["trademaster*"])`. The `finagent` package is
   excluded, so `pip install` of TradeMaster does not provide it.

2. **It does not depend on TradeMaster.** `grep -rn trademaster finagent/`
   returns zero matches. A submodule would pull in ~950 files of an unrelated
   reinforcement-learning platform to get 65 files we actually use.

3. **We must write files next to the package.** `finagent/utils/file_utils.py`
   defines `get_project_root()` as three `dirname` calls up from itself, and
   `read_resource_file()` asserts every prompt template path begins with `res/`.
   So `res/` has to sit beside `finagent/`. Upstream ships **no `res/`
   directory** — the prompt templates are absent from the release (see
   "Known gaps"). Authoring them means writing into the package's parent, which
   is exactly what a submodule makes awkward and a vendored copy makes natural.

4. **Provenance is better, not worse.** The pinned SHA above records the exact
   agent version. Any change we make to the agent appears as a normal commit in
   this repository's history, so the experiment's modifications are auditable in
   one diff rather than split across two repositories.

## Local modifications

Only `main.py`, which is adapted from upstream `tools/finagent/main.py`. The
complete diff:

```diff
-ROOT = str(Path(__file__).resolve().parents[2])
+ROOT = str(Path(__file__).resolve().parent)
+
+from harness.snapshot_fix import install as install_snapshot_fix
+install_snapshot_fix()
+from harness.memory_fix import install as install_memory_fix
+install_memory_fix()
+import harness.seeded_provider  # registers SeededOpenAIProvider
+import harness.rocco_provider  # registers RoccoProvider (the scored runs)
+import harness.offline_provider  # registers OfflineTestProvider (tests only)
+from harness.checkpoints import prune as prune_checkpoints

-default=os.path.join(ROOT, "configs", "finagent", "exp", "trading", "AAPL.py")
+default=os.path.join(ROOT, "configs", "exp", "trading", "SPY.py")
+
+parser.add_argument("--no_valid", dest="if_valid", action="store_false")

 provider = PROVIDER.build(cfg.provider)
+if hasattr(provider, "start_receipts"):  # RoccoProvider: calls.jsonl in the run folder
+    provider.start_receipts(exp_path)

-    kline_path = plots.plot_kline(state=state, info=info, save_dir=save_dir)
+    kline_path = plots.plot_kline(state=state, info=info, save_dir=save_dir, mode=mode)
+    if kline_path is None:
+        raise RuntimeError(...)

-    if len(trading_records["date"]) <= 0:
+    # plot_trading drops the latest record, so it needs two to draw anything.
+    if len(trading_records["date"]) < 2:
         trading_path = None
     else:
         trading_path = plots.plot_trading(records=trading_records, info=info, save_dir=save_dir)
+        if trading_path is None:
+            raise RuntimeError(...)

-        memory.save_local(memory_path=cfg.memory_path)
+        memory.save_local()                      # end of training

         save_json(trading_records, os.path.join(trading_records_path, ...))
+        prune_checkpoints(memory_path)           # end of each day
```

The `mode=mode` change is a **lookahead fix**. `finagent/plots/kline.py::plot_kline` cuts
the chart at today only when `mode != "train"`, but `PlotsInterface.plot_kline`
defaults `mode="train"` and the released `main.py` never passed it. So every
Kline image, including in evaluation, showed the next `look_forward_days`
(14) trading days to the vision model. Training charts still show them, by
design: the training templates are hindsight learning.
`harness/check_templates.py` fails if the argument is removed.

The rest make **chart failures loud**. `PlotsInterface` catches any rendering
error, prints it and returns `None`, and `finagent/prompt/custom.py` then sends
"There is no figure as it is trading initialised." in place of the image. So a
broken chart setup runs the whole study without charts and nothing fails.
Found in the first smoke test:

- On macOS, the Chrome that `snapshot-selenium` starts cannot read
  `~/Desktop`, so every chart failed. `harness/snapshot_fix.py` renders from a
  temporary directory instead, and reuses one Chrome rather than leaking one
  per chart. `main.py` installs it at startup; nothing installed is edited.
- `main.py` now raises if either chart comes back `None`.
- The trading chart drops its latest record, so on day 2 (one record) it had
  nothing to plot and raised inside the `try`. The released code therefore
  already sent "no figure" on day 2, by accident. `< 2` makes that explicit,
  so the new check does not fire on it.

`harness/check_templates.py` fails if the snapshot fix or either check is
removed.

**Memory keys.** `BasicMemory.add` keys each entry by the current time to
the second, so entries added within one second overwrite each other in
`memory.json` while all their vectors stay in the index, pointing at the one
survivor. Market intelligence adds one entry per news item in a tight loop,
so any step with several items loses all but the last. One placeholder item a
day hid this; weekly bars (a week's items per step) or any real news feed
trip it every step (an offline weekly run kept 12 of 57). `harness/memory_fix.py`,
installed by `main.py`, appends a sequence number to the key. Stage 0 fails
without it, and `harness/test_resume.py` checks it.

**Charts as text.** With `chart_mode = "text"` the configs use the
`*_text.html` reflection templates, whose modules hold a table where the chart
image was. `main.py` builds both tables every step (`harness/chart_text.py`),
mirroring `finagent/plots/kline.py` and `trading.py`, including the evaluation
cut at the current week. No vendored code changes.

**Position sizing.** Upstream's agent is all-in or all-out. `harness/target_exposure.py`,
installed by `main.py`, makes the decision a target exposure of 0, 25, 50, 75 or
100% and replaces the environment's trade sizing to reach it. `main.py` records the
target and replays it on resume, and the decision and reflection prompt modules ask
for it. Stage 0 fails without it. This is a change of method, in all arms, recorded
in `PREREGISTRATION.md`.

**Nested answer fields.** Upstream checks only an answer's top-level fields, but
`finagent/prompt/helper.py` reads the low-level reflection's three
`*_term_reasoning` fields inside `reasoning`. `harness/answer_checks.py`, installed
by `main.py`, re-asks an answer missing one, as upstream does for a missing
top-level field (`harness/test_answer_checks.py`). Only answers that would have
crashed the run are affected.

**Weekly steps.** No vendored code changes. FinAgent counts everything in
price rows (the environment's step, `look_back_days`, the reflection
horizons), so `harness/build_weekly.py` supplies weekly bars and the configs
count in weeks. Prompt wording that said "days" or "today" for the step now
says "weeks" or "this week" (`res/prompts/`, not vendored).

**Resuming.** Upstream already saves a checkpoint after every day (the memory
under `memory_records/memory_<D>/`, then the records under
`trading_records/trading_records_<D>.json`) and can restart from one
(`--checkpoint_start_date`, `--memory_path`, `--trading_record_path`), replaying
the recorded actions through the deterministic environment. Two changes make
that usable for multi-day runs. Training's final memory now always goes to
the run's own `memory/` folder; before, a run started with `--memory_path`
saved it back over the checkpoint it had loaded. And old memory snapshots are
pruned each day, keeping the newest two, since each holds the whole memory
(about 9 GB per run otherwise). `harness/run_arm.py` finds the newest complete
checkpoint (`harness/checkpoints.py`) and passes the three arguments.
FinAgent's 5-step "recent history" buffers are not saved, but nothing outside
`finagent/memory/interface.py` reads them, so no prompt depends on them.
`harness/test_resume.py` proves the round trip with an offline model, and
`harness/check_templates.py` fails if either change is removed.

`--no_valid` exists because `--if_valid` is `store_true` with `default=True`,
so evaluation could never be switched off. `harness/run_arm.py` uses it to
train each arm once.

**Seed and temperature.** `finagent/provider/provider.py::create_completion`
defaults to `temperature=1.0, seed=42`, and no caller overrides them, so every
call in every run used seed 42. `harness/seeded_provider.py` subclasses
`OpenAIProvider` (registered as `SeededOpenAIProvider`, which both configs use)
and takes both from the config, so each repeat can have its own seed. The
vendored provider is not edited.

**Rocco.** The scored runs use `harness/rocco_provider.py` (`RoccoProvider`,
also a subclass of `OpenAIProvider`, keeping its embedding methods). It sends
chat requests to Qwen on Rocco with thinking on and Qwen's sampling, returns
only the final answer, re-asks an incomplete one with a new seed, waits out
server outages, and writes `calls.jsonl` receipts. Upstream callers never pass
`max_tokens`, so its 4096 default would have applied; the provider uses its own
(set in the configs: 32768, counting thinking). `SeededOpenAIProvider` remains for gpt-4o smoke tests.

## Vendored asset: echarts

`tools/echarts-5.4.3/dist/echarts.min.js` is Apache ECharts 5.4.3 (Apache-2.0),
fetched from `https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js`,
SHA-256 `1156429a16a38cb8604dcc6518c19406d4226142d908f8edd2e3531443c54d19`.
`finagent/plots/interface.py` copies it before rendering every chart. It is
not in the upstream release, and without it the copy fails inside a
`try/except`, so every chart silently becomes "There is no figure" and the
agent runs without images.

`finagent/` itself is **unmodified**. Keep it that way: if the agent needs to
change, record the change here first so the protocol stays auditable.

## Known gaps in the upstream release

- **No prompt templates.** The repository contains **zero `.html` files**.
  They have been reconstructed from Appendix F of the paper. See
  `res/prompts/template/README.md` for the inventory, the three corrections to
  the printed text, and the three partials the paper never printed.
- **Retired model IDs.** `configs/openai_config.json` and the experiment configs
  pin `gpt-4-1106-preview`, `gpt-4-vision-preview`, and
  `text-embedding-3-large`. The first two no longer exist. The vision model
  drives both reflection modules, which consume rendered Kline/trading charts,
  so its replacement must be vision-capable.
- **Config path drift.** Upstream configs reference
  `configs/openai_config.json` while the file ships at
  `configs/finagent/openai_config.json`. Our layout uses the former, and its
  `key_var` is the standard `OPENAI_API_KEY` rather than upstream's
  `OA_OPENAI_KEY`.
- **Unpinned dependencies.** Upstream pins nothing. It needs
  `beautifulsoup4<4.13`: from 4.13, a deep-copied tag loses an attribute set
  to `None`, and FinAgent sets the trading chart's `src` to `None` on the
  first step, then reads it back, so the first high-level reflection crashes
  with `KeyError: 'src'`. Pinned in `requirements-agent.txt`, and checked by
  Stage 0. The agent runs in its own `agent/.venv` so these pins don't
  constrain the data pipeline.
- **No strategy records.** The run reads performance records for four
  technical strategies and buy-and-hold from `res/strategy_record/`, and exits
  without them (the Appendix F templates never display them). Upstream ships neither the files nor the code that made
  them. `harness/build_strategy_records.py` writes them from the training
  window only.

## Refreshing

`./refresh_vendor.sh` re-downloads the pinned commit and reports any drift
between upstream and our copy. It does not overwrite; it only reports.
