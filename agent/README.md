# Behavioural guidance in an LLM trading agent

The experimental arm of this project. It asks one question: **does adding
behavioural alternative data to an existing trading agent improve its net
returns?**

The agent is FinAgent (Zhang et al., KDD '24), vendored unmodified — see
[VENDOR.md](VENDOR.md) for provenance and the two-line diff. The behavioural
data comes from [`../Data Pipelining/`](../Data%20Pipelining/). The XGBoost work
in [`../Model/`](../Model/) is the preliminary study that motivated the feature
choice.

## The design in one paragraph

FinAgent already accepts an "expert guidance" input, loaded from a parquet file
and rendered into the decision prompt. We write our behavioural bundle into that
slot. The **treatment** arm points `guidance_path` at the file; the **control**
arm sets it to `None`, and the agent receives the literal string
`"There is no guidance today."` Everything else — agent code, model, prompts,
memory, market inputs, costs, seeds — is identical. The two configs differ by one
line, and [`harness/check_arms.py`](harness/check_arms.py) fails the run if that
stops being true.

A third arm, **thesis**, gets the same bundle with a short account of Atwater's
Confidence Map added, from `res/thesis/atwater_confidence_map.txt`. Its config
also differs by that one line, and `run_arm.py` refuses it until the text is
approved (`FROZEN_THESIS_SHA256`).

The model reads the two charts as text tables, not images, in all arms
(`chart_mode = "text"`, `harness/chart_text.py`), because Rocco serves Qwen
without its vision file.

In all three arms the agent sizes its position. It names a target exposure of 0,
25, 50, 75 or 100% instead of BUY, HOLD or SELL (`harness/target_exposure.py`), a
deliberate departure from FinAgent's all-in, all-out agent. Buy-and-hold is the
reference.

## Layout

```
agent/
├── finagent/        vendored upstream package — DO NOT EDIT (see VENDOR.md)
├── res/             prompt templates, partials, trader profiles, asset info
├── configs/
│   ├── openai_config.json        OpenAI key variable + embedding model
│   ├── exp/trading/SPY.py         treatment arm
│   ├── exp/trading/control_SPY.py control arm
│   ├── downloader/  upstream price/news download configs
│   └── processor/   upstream feature-processing configs
├── harness/
│   ├── build_guidance.py  Data Pipelining features -> guidance parquet
│   ├── fetch_prices.py    SPY daily prices for the agent
│   ├── build_weekly.py    daily prices, news, guidance -> weekly bars (datasets/weekly/)
│   ├── memory_fix.py      unique memory keys, installed by main.py
│   ├── target_exposure.py position sizing: target exposure replaces BUY/HOLD/SELL, installed by main.py
│   ├── chart_text.py      the two charts as text tables (chart_mode = "text"; Rocco has no vision file)
│   ├── build_strategy_records.py  strategy performance records (training window)
│   ├── fetch_news.py      the frozen news both arms read (Alpaca), by the pre-registered rule
│   ├── stub_news.py       placeholder news, smoke tests only
│   ├── snapshot_fix.py    chart rendering fix, installed by main.py
│   ├── rocco_provider.py  Qwen on Rocco (thinking on) + OpenAI embeddings; receipts
│   ├── test_rocco_provider.py  the provider against a stub Rocco, offline
│   ├── pilot_rocco.py     probe Rocco (text, image); size runs from a pilot
│   ├── cutoff_probe.py    where the model's memory of SPY prices ends
│   ├── seeded_provider.py per-run seed and temperature on OpenAI (gpt-4o smoke tests)
│   ├── run_arm.py         train once per arm, then the evaluation repeats; resumes
│   ├── checkpoints.py     finds the newest complete per-day checkpoint; prunes old ones
│   ├── offline_provider.py  no-network stand-in model, for tests only
│   ├── test_resume.py     crash-and-resume test against an uninterrupted run
│   ├── check_arms.py      asserts the arms are comparable
│   ├── evaluate.py        InvestorBench-protocol scoring + contrasts
│   ├── test_evaluate.py   checks the scorer against a replica of the env
│   └── check_templates.py Stage 0: offline prompt and lookahead checks
├── tools/           upstream data download scripts (unmodified) + echarts 5.4.3
├── datasets/        built inputs (gitignored)
├── workdir/         run outputs (gitignored)
├── results/         kept outputs: the cutoff probe's answers and receipts
├── PREREGISTRATION.md  dated decisions fixed before seeing their results
└── main.py          upstream entry point, lightly changed (see VENDOR.md)
```

`finagent/utils/file_utils.py::get_project_root()` resolves to this `agent/`
directory, which is why `res/`, `configs/` and `datasets/` sit here rather than
at the repository root. Do not move `finagent/` without re-checking that.

## Setup

The agent has its own environment, `agent/.venv`, separate from the
repository-root `venv/` the data pipeline uses. FinAgent needs older pins
(`pandas<3`, `beautifulsoup4<4.13`) that the pipeline should not be held to.
Tested with Python 3.12 on macOS (Intel) with Google Chrome installed.

```bash
# 1. Environment (from agent/). Gitignored.
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip

# 2. Packages. requirements-agent.txt is the full list; the smoke test ran
#    without its news-scraping group (langchain-community, unstructured,
#    playwright), which only the upstream news downloader imports.
.venv/bin/python -m pip install -r requirements-agent.txt

# 3. Keys, in the repository-root .env (gitignored; see .env.example).
#    OPENAI_API_KEY: embeddings for FinAgent's memory (Rocco serves none).
#    Rocco needs no key: the SSH tunnel (workbench/starter/scripts) or running
#    on Rocco itself gives access. OPENROUTER_API_KEY only for backend="openrouter".
```

Charts are rendered in headless Chrome through Selenium, which fetches a
matching chromedriver itself. `main.py` installs
[`harness/snapshot_fix.py`](harness/snapshot_fix.py) so this works from under
`~/Desktop` (see VENDOR.md).

Verify the install before touching anything else:

```bash
.venv/bin/python harness/check_templates.py   # Stage 0, includes an environment check
.venv/bin/python harness/check_arms.py
```

## Prompts and the Stage 0 check

The upstream release shipped no prompt templates. They have been rebuilt from
Appendix F of the paper under `res/prompts/`: 10 templates, 27 partials (24
transcribed, 3 authored), the trader profiles and the SPY metadata.
[`res/prompts/template/README.md`](res/prompts/template/README.md) lists every
change from the printed text.

**Stage 0** checks them offline, with no API calls:

```bash
.venv/bin/python harness/check_templates.py                        # exit 0 = no FAIL
.venv/bin/python harness/check_templates.py --show valid/decision  # read one resolved prompt
```

It targets failures FinAgent doesn't report: placeholders sent to the model as
literal `$$key$$`, paragraphs silently dropped, output tags the parser needs but
the prompt never asks for, and three lookahead paths. Those are future returns
in evaluation-mode text, the Kline chart showing future prices (fixed in
`main.py`), and training memory overlapping the start of evaluation. Each
hazard was checked by injecting it and confirming the checker fails: 8 of 8
caught.

**Current status: 0 FAIL, 0 WARN.**

## Choosing the dates

The dates are derived from the model by a fixed rule, not chosen by looking at
the market:

| | rule | with Qwen3.8-27B (memory of SPY to about January 2025) |
|---|---|---|
| evaluation start | first day of the month after the model's knowledge cutoff | 2025-02-01 |
| evaluation end | last date every bundle feature has data | 2026-10-31, in the frozen snapshot |
| training | the 12 months ending at least 15 weeks before evaluation | 2023-10-19 → 2024-10-19 |

Why each one:

- **After the cutoff.** A model scored on a period it read about in pretraining
  can trade from memory. That inflates every arm and, worse, gives it no reason
  to use the guidance. Training may sit before the cutoff.
- **The gap.** Training reflections are written with 14 weeks of hindsight
  and are retrieved during evaluation, so evaluation must start at least 15
  weeks (105 days) after training ends (Stage 0 enforces it; here exactly 105).
- **Length.** The bootstrap resamples 4-week blocks. This window (145 weekly
  bars) gives about 36 of them.

**One step is one trading week.** The agent decides once a week, after the
week's last close, on weekly bars (`harness/build_weekly.py`): the poster's
design, the behavioural data's own cadence, and about a fifth of the model
calls of daily steps. The number of weekly returns behind the primary outcome
(mean weekly net return) is the same either way. Horizons are 1, 4 and 14
weeks; 14 is also the chart window and the decision history, because FinAgent
computes its strategy signals on the chart's rows and three of them need 15.
This departs from FinAgent and InvestorBench, which step daily.

Why January 2025: Qwen publishes no cutoff, so `harness/cutoff_probe.py` measured
its memory of SPY's prices. The pre-registered rule gave 2023-04, but the answers
track SPY's price level through January 2025 and stop there. The reasoning and the
decision are in [`PREREGISTRATION.md`](PREREGISTRATION.md), and the answers in
`results/cutoff_probe/`.

### Knowledge cutoffs of the two candidate models (looked up 2026-11-01)

| model | published cutoff | released | source |
|---|---|---|---|
| Qwen3.8-27B (Rocco) | **none published.** Alibaba publishes no cutoff for any Qwen model; Epoch AI lists it as "Unknown". The only figure is a Hugging Face user reporting the model *says* "early 2025", which is not evidence. | 2026-08-14 | [Epoch AI](https://epoch.ai/models/qwen-3-8-27b), [HF discussion #8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/discussions/8) |
| Gemini 3.8 Flash (OpenRouter) | **March 2026**, with a caveat: "users can expect updated information for some domains while in others they may experience the model's knowledge is limited to January 2025 (in line with the Gemini 3 Model Family)". OpenRouter's catalog lists no cutoff. | 2026-09-02 | [Google model card](https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-3-8-Flash-Model-Card.pdf) (published September 2026) |

What the rule gives for each cutoff, with the evaluation end at 2026-10-31:

| cutoff taken as | evaluation start | weekly bars | 4-week blocks | training must end by |
|---|---|---|---|---|
| gpt-4o's 2023-10 (the earlier configs) | 2023-11-01 | 157 | 39 | 2023-07-19 |
| **January 2025 (the configs; Qwen's measured memory, Gemini's caveat)** | **2025-02-01** | **91** | **22** | **2024-10-19** |
| March 2026 (Gemini's stated cutoff) | 2026-04-01 | 31 | 7 | 2025-12-17 |

So on Gemini's own figure the rule leaves 31 weeks, too few to bootstrap. For
Qwen nothing published fixes a date at all. Neither published figure says
whether the model remembers **SPY's prices**, which is what the rule guards
against. [`harness/cutoff_probe.py`](harness/cutoff_probe.py) asks
the model directly: for each month 2022-03 to 2026-09, SPY's month-end close
and its direction against the month before, from memory, scored against our
price file. 2026-09 is after both releases, so it shows what guessing looks
like. The probe reports the last month the model still remembers, and its
threshold and rule are fixed in [`PREREGISTRATION.md`](PREREGISTRATION.md).

## The model: Qwen on Rocco

Both arms call stock Qwen3.8-27B, 4-bit (`unsloth/Qwen3.8-27B-GGUF`, file
`Qwen3.8-27B-UD-Q4_K_M.gguf`), served by llama.cpp on the lab's Rocco server,
through [`harness/rocco_provider.py`](harness/rocco_provider.py), with thinking on
(effort `medium`; `xhigh` until 2026-11-12, see the pre-registration log), Qwen's recommended thinking
sampling (temperature 1.0, top_p 0.95, top_k 20, min_p 0) and the repeat's seed.
Only the final answer reaches FinAgent; an answer that was cut off, empty or
came without thinking is asked again with a new seed, at most 3 times. Each run
folder gets `calls.jsonl`: the settings, what the server reported it was
serving, and every request with its stage, seed, tokens, time, answer and
thinking. Embeddings stay on OpenAI (`text-embedding-3-large`).

The server calls any model `rocco`, so the name does not identify the weights.
The provider reads `/props` before every request and stops the run if the file
is not the config's `served_file` or no vision file is loaded; `run_arm.py` also
refuses a folder made with another `served_file`. Results from different weights
must not be pooled. On 2026-11-03 the server took text but rejected images
(no `mmproj` loaded), and FinAgent cannot run until one is.

**The other route: Gemini 3.8 Flash on OpenRouter.** Set `route = "openrouter"`
in both configs (`check_arms.py` holds them equal) and add `OPENROUTER_API_KEY`
to `.env`. The model is `google/gemini-3.8-flash`. Its catalog entry takes
images, `temperature`, `top_p` and `seed`, but not `top_k` or `min_p`, and offers
effort low/medium/high, so this route sends effort `high`, temperature 1.0 and
top_p 0.95 (Gemini's defaults) and nothing else. Each run checks the live
catalog entry before its first call and stops if the model cannot take any of
that. Routing is pinned: no fallback to a provider that ignores a parameter. At
the listed $0.825 / $4.125 per million input / output tokens (thinking billed
as output), the pilot's `--summarize` gives the real cost per step. Keep each
route in its own `--workdir`; `run_arm.py` refuses to reuse or continue a run
folder made on the other one. Gemini's knowledge cutoff, not Qwen's, would
then set the dates.

Before the first run, and whenever the server build changes:

```bash
.venv/bin/python harness/test_rocco_provider.py   # offline, ~15 s
.venv/bin/python harness/pilot_rocco.py           # 2 calls: text, and an image it must read
.venv/bin/python harness/pilot_rocco.py --route openrouter   # the same against Gemini
```

### Running on Rocco

Set up 2026-11-01 under `ben` (Ubuntu 24.04, Python 3.12):

- **Code:** `~/research`, a clone of `agent-harness` from a git bundle (Rocco
  has no GitHub credentials; remote `bundle` points at
  `~/research-setup/research.bundle`). To update it from the laptop, run this
  from the repository root after committing:
  ```bash
  git bundle create /tmp/research.bundle agent-harness
  scp -P 13110 -i ~/.ssh/ben_rocco_ed25519 /tmp/research.bundle ben@rocco.cs.wm.edu:research-setup/
  ssh -p 13110 -i ~/.ssh/ben_rocco_ed25519 ben@rocco.cs.wm.edu 'cd ~/research && git pull -q bundle agent-harness && git log --oneline -1'
  ```
  Datasets are gitignored and were copied separately; copy them again after a
  rebuild.
- **Environment:** `agent/.venv`, installed with the laptop's exact package
  versions as constraints (`~/research-setup/laptop-freeze.txt`).
- **Charts:** the system browser is Ubuntu's snap Chromium, which Selenium cannot
  drive. `harness/snapshot_fix.py` therefore uses Chrome for Testing, which
  Selenium downloads to `~/.cache/selenium` (Chrome 156, about 430 MB), without
  its sandbox (see that file for why that is safe here).
- **Keys:** create `~/research/.env` yourself with `OPENAI_API_KEY` (embeddings)
  and `chmod 600` it. The home directory is readable by the `grad` group.
- **Run:** inside `tmux`, so a dropped SSH session does not stop the run, and
  against the local port rather than the tunnel:
  ```bash
  tmux new -s control
  cd ~/research/agent && .venv/bin/python harness/run_arm.py --arm control \
      --cfg-options provider.base_url=http://127.0.0.1:8000/v1
  ```
- **Disk:** the shared disk was 98% full (23 GB free) on 2026-11-01.

Verified there: Stage 0, `check_arms`, the evaluator (10/10), the provider
(15/15) and the end-to-end resume test with real charts (5/5).

Both reflection stages send chart images. If the image probe fails, the served
route does not take images and those stages need a text version of their
charts, in both arms, before anything is run. `pilot_rocco.py`'s docstring has
the short FinAgent pilot and `--summarize`, which projects the run times from
its receipts. On Rocco itself, override `provider.base_url=http://127.0.0.1:8000/v1`
(the configs point at the laptop tunnel, port 18000).

## Running

All inputs are built from the experiment config's dates. Run from `agent/`:

```bash
# Inputs (datasets/ and res/strategy_record/ are gitignored).
.venv/bin/python harness/fetch_prices.py            # SPY daily prices, yfinance
.venv/bin/python harness/build_guidance.py          # treatment input; sentiment cut points from training only
.venv/bin/python harness/build_weekly.py            # weekly bars, and news/guidance stamped to them
.venv/bin/python harness/fetch_news.py              # the frozen news; reuses its download
.venv/bin/python harness/build_weekly.py            # again, to stamp that news onto the bars
.venv/bin/python harness/build_strategy_records.py  # strategy records FinAgent requires, training window only

# Checks, then the runs.
.venv/bin/python harness/check_templates.py
.venv/bin/python harness/check_arms.py
.venv/bin/python harness/run_arm.py --arm control --jobs 2   # train once, then 5 evaluation repeats
.venv/bin/python harness/run_arm.py --arm data               # side by side: at most 4 requests at once
.venv/bin/python harness/run_arm.py --arm thesis             # refused until the thesis text is approved
```

[`harness/run_arm.py`](harness/run_arm.py) trains each arm **once**
(`SPY_<arm>_train`), then runs each evaluation repeat (`SPY_<arm>_run<k>`) from
its own copy of that training memory, with seed `k`. It sets all four tags per
run, checks the memory actually reloaded (FinAgent's loader swallows errors),
and skips finished stages.

**Interrupted runs resume.** Re-run the same command after a crash or a model
server outage: an unfinished stage continues from its newest complete per-day
checkpoint ([`harness/checkpoints.py`](harness/checkpoints.py)) instead of
starting over, so at most the day in progress is redone. The log of each
interrupted attempt is kept as `run.attempt<N>.log`. Only the two newest memory
snapshots are kept per run (each holds the whole memory). `--workdir
workdir/pilot` keeps a pilot or test run away from the real ones.
`harness/test_resume.py` crashes a run once in training and once in
evaluation, resumes it, and checks it ends identical to an uninterrupted run.

This is a **pre-registered design choice**: the repeats measure variability in
the evaluation period given one training history, not variability between
training histories. It removes 12 of 15 training runs, about 19% of the API
cost. The long-term memories carry over in full. (FinAgent's 5-step "recent
history" buffers are not saved, but no prompt reads them.)

**News.** Both arms read one frozen selection of Alpaca (Benzinga) articles,
built by `harness/fetch_news.py` under a pre-registered rule: articles with text,
at most 20 per weekly bar, evenly spaced by publication time, headline plus the
first 2,000 characters. It needs `ALPACA_API_KEY_ID` and `ALPACA_API_SECRET_KEY`
from a free paper-trading account in the root `.env`. Alpaca says its data may not
be redistributed, so article text stays out of git and out of the thesis: only
article ids and counts are committed, under `results/news/`. The same applies to
anything from `workdir/`, whose memories and logs quote the articles.

For a smoke test without the key, `harness/stub_news.py` writes one labelled
placeholder item per day to `datasets/news_stub/`; `build_weekly.py` turns it into
`datasets/weekly/news_stub/`, which a run has to opt into:

```bash
.venv/bin/python harness/stub_news.py && .venv/bin/python harness/build_weekly.py
T=SPY_control_smoke
.venv/bin/python -W ignore main.py --config configs/exp/trading/control_SPY.py --if_train \
  --cfg-options tag=$T dataset.tag=$T memory.tag=$T plots.tag=$T \
  dataset.news_path=datasets/weekly/news_stub \
  train_environment.start_date=2024-06-07 train_environment.end_date=2024-06-28 \
  valid_environment.start_date=2025-02-07 valid_environment.end_date=2025-02-28
```

Score every finished run against buy-and-hold:

```bash
.venv/bin/python harness/evaluate.py        # writes workdir/evaluation/report.md
.venv/bin/python harness/test_evaluate.py   # the evaluator's own checks
```

## Evaluation: InvestorBench protocol

Runs are scored by [`harness/evaluate.py`](harness/evaluate.py) using the
protocol of Li et al. (2025), *INVESTORBENCH* (ACL 2025):

- **Metrics** (their Appendix B): Cumulative Return (CR %), Sharpe Ratio (SR),
  Annualized Volatility (AV %), Maximum Drawdown (MDD %) on log returns per
  step (weekly here, annualised with 52; the paper's steps are daily).
  CR and SR are primary, as in their Section 3.3.
- **Repetition** (their Section 4.1): each arm is run several times, five in the
  paper. The reported trajectory is the run holding the median CR, SR, AV and MDD.
  If those fall in different runs, it is the run holding the median SR.
- **Baseline:** buy-and-hold on the same asset and window, sized and charged
  exactly as the environment would size and charge a day-one BUY.

Three departures, each deliberate and documented in the module:

1. **Net of costs.** Returns come from portfolio value, which already has the
   transaction cost removed. Their Eq. 8 is frictionless.
2. **Sharpe is the standard annualised one, with the risk-free rate stated.** The
   paper doesn't give its convention. Its reported values are exactly 0.48× the
   standard annualised Sharpe implied by its own CR and AV (checked on four
   buy-and-hold rows). **Our SR can't be compared with their tables.**
3. **Inference is added.** InvestorBench reports one trajectory per model and
   runs no tests. Each contrast here gets a two-level bootstrap: runs are
   resampled within each arm, then weeks in circular blocks. The contrast is
   ΔCR, which equals the summed difference in log returns. So it's also the
   abstract's primary outcome. `data − control` is primary; the thesis
   contrasts are secondary.

Why point 3 matters: in a synthetic test with **random** agents and no real
effect, the median-trajectory table showed an 11-point CR gap between arms. The
bootstrap put the real difference at +2.00 pp, 95% CI [−16, +22]. The headline
table describes the runs but can't show that the arms differ.

**Record alignment.** `EnvironmentTrading.step()` saves the post-trade value
before advancing the date, so `valid_records.json` pairs each date with the
*previous* day's marked value. `load_run()` realigns them.
`harness/test_evaluate.py` proves this against a replica of `step()`, and a
deliberately broken copy of the realignment fails two of its tests.

### Run layout the evaluator expects

```
workdir/trading/<ASSET>_<arm>_run<k>/valid_records.json   # arm: control | data | thesis
```

### Protocol items to set before the first scored run

- **Temperature (decided).** InvestorBench fixes 0.6; the released FinAgent
  uses 1.0. With Qwen in thinking mode the configs use Qwen's recommended 1.0
  (with top_p 0.95, top_k 20), set in `provider` (`harness/rocco_provider.py`).
- **Seed (handled).** FinAgent hardcodes `seed=42` for every call; with shared
  training memory the repeats could then come out near-identical.
  `run_arm.py` gives repeat `k` seed `k`. The evaluator still warns if an
  arm's runs share identical value paths.
- **Per-run tags (handled).** `memory.tag`, `plots.tag` and `dataset.tag` are
  fixed when the config is parsed, so overriding only `tag` would share one
  memory folder between repeats. `run_arm.py` sets all four.
- **Operating costs (decided).** The abstract promises returns net of "trading
  and operating costs". The evaluator deducts trading costs only. On Rocco the
  model costs GPU time rather than API fees (embeddings cost cents), which is
  negligible next to the $1M book, so operating costs are reported separately
  (`PREREGISTRATION.md`).
- **Name collision.** FinAgent's own `finagent/metrics/metrics.py` uses `CR` for
  the *Calmar* ratio, and its `SR` scales with √(days in sample). Don't mix its
  numbers with these.

## Data coverage in the study window

Measured on the frozen snapshot over training (2023-10-19 to 2024-10-19, 367 days)
and evaluation (2025-02-01 to 2026-10-31, 638 days):

| feature | training | evaluation |
|---|---|---|
| `overall_confidence_index`, `fear_greed_ratio`, `asset_spectrum_zscore`, the three composites | 100.0% | 100.0% |
| `gdelt_bq_avg_tone` | 100.0% | 97.3% |
| `valence_mean`, `energy_mean`, `chart_turnover` | 100.0% | 90.3% |

Music falls below the 95% that `build_guidance.py` flags because of one gap,
2026-05-29 to 2026-07-30, before live collection took over. The agent is told
"unavailable" on 11 of the 91 evaluation bars (`PREREGISTRATION.md`).

Two decisions are baked into that table and should not be quietly undone:

**Use `gdelt_bq_avg_tone`, not `gdelt_avg_tone`.** The DOC API series is missing
all of 2023 and 2024 — 46% coverage here. The BigQuery series is a strict
superset (zero days where the API has tone and BigQuery does not). They are not
blended: different slices, different dispersion (sd 0.229 vs 0.143 across their
553 overlapping days, r=0.686), and splicing them would create a false regime
change at 2025-01. This matches the rule already stated in
`../Data Pipelining/dataCollection/backfills/gdelt_bq_backfill.py`.

**The live-collected sentiment path is effectively empty in this window.**

| feature | coverage |
|---|---|
| `vader_hist_sentiment_compound_mean` | 8.9% |
| `trend_topic_sentiment_compound_mean` | 1.3% |
| `vader_sentiment_compound_mean` | 1.3% |
| `finance_sentiment_compound_mean` | 1.2% |
| `youtube_sentiment_compound_mean` | 1.1% |

These began collecting around July 2026, so they cover the last weeks of the
window and nothing before. None belong in the bundle, and the study's news
signal rests entirely on GDELT. Say so in the paper rather than letting the
feature inventory imply four independent news sources.

### Remaining gaps in `gdelt_bq_avg_tone`

```
2025-06-15 -> 2025-07-01   (17 days, inside the evaluation window)
2026-08-13 -> today        (the tail; sets the evaluation end date)
```

The tail gap grows by a day every day until the backfill is re-run: the daily
collection workflow gathers raw source files but never touches
`news_historical_daily.csv`, which only `gdelt_bq_backfill.py` writes.

Both are collection recency, not source limitations — the backfill's own usage
example ends at `--end 2026-08-13`, which is exactly where the tail gap starts.
Closing them (needs your own GCP auth; see that module's setup notes):

```bash
cd "../Data Pipelining"
python -m dataCollection.backfills.gdelt_bq_backfill --start 2025-06-15 --end 2025-07-01 --dry-run
python -m dataCollection.backfills.gdelt_bq_backfill --start 2025-06-15 --end 2025-07-01
python -m dataCollection.backfills.gdelt_bq_backfill --start 2026-08-13 --dry-run
python -m dataCollection.backfills.gdelt_bq_backfill --start 2026-08-13
python -m features.news_reconcile
python -m features.build_feature_matrix
```

The writer merges rather than overwrites, so a partial run cannot destroy
existing history. Always `--dry-run` first — BigQuery is metered.

## Before the first scored run — freeze these

The abstract commits to freezing the protocol in the first four weeks. The
decisions that must be written down and not revisited:

1. **Model.** Qwen3.8-27B on Rocco, every stage (`llm_model = "rocco"` in
   both configs; Stage 0 checks each stage names it). The reflection modules
   send rendered charts, so the served route must take images (pilot).
   Freeze the server build: `calls.jsonl` records what it reported.
2. **The feature bundle, and the data behind it.** `BUNDLE` in
   `harness/build_guidance.py`, built only from the frozen feature-matrix
   snapshot it names (commit `405b8ed`, collection through 2026-11-01; Stage 0
   and the build both refuse any other). The daily collection re-fetches Google
   Trends in full and rescales its whole history, so a rebuilt matrix changes
   past search values: between the 2026-09-20 and 2026-11-01 fetches the six
   search features correlated 0.91-0.96 over the study window and the sentiment
   label differed on 19% of days. Limitation to state: each stored Trends value
   is scaled against a window that runs past its own date, and no point-in-time
   archive exists to avoid that. Spotify has no snapshot for 2026-09-24 or
   2026-10-05 (neither is a weekly bar date).
3. **The verbalisation.** How numeric features become prose, and the thesis text
   (`res/thesis/atwater_confidence_map.txt`). These are the places analyst
   judgement enters the treatments.
4. **Asset and date range.** `SPY`, with dates derived from the model's
   knowledge cutoff by the rule in "Choosing the dates". Freeze the rule, not
   just the dates it produced (`PREREGISTRATION.md`).
5. **The news.** `harness/fetch_news.py`: the selection rule and the snapshot it
   names (`FROZEN_NEWS_SHA256`; Stage 0 and the build both refuse any other). A
   later download can differ because articles get edited, so keep
   `datasets/news/raw_alpaca_SPY.jsonl`.
6. **Position sizing.** Target exposure of 0, 25, 50, 75 or 100%
   (`harness/target_exposure.py`, and the decision prompts). The evaluator reports
   average exposure and turnover beside the four protocol metrics.
7. **The auxiliary strategy agents stay on (decided).** FinAgent's own ablation
   (paper Table 5) shows they *reduced* crypto return by 21%, and running without
   them would isolate our guidance more cleanly. They stay to keep the agent close
   to the published system (`PREREGISTRATION.md`).
8. **Repetitions.** The abstract promises repeated runs to characterise
   variability; LLM sampling is the dominant noise source.
