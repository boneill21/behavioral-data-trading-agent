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

## Layout

```
agent/
├── finagent/        vendored upstream package — DO NOT EDIT (see VENDOR.md)
├── res/             prompt templates, partials, trader profiles, asset info
├── configs/
│   ├── openai_config.json        provider + model IDs
│   ├── exp/trading/SPY.py         treatment arm
│   ├── exp/trading/control_SPY.py control arm
│   ├── downloader/  upstream price/news download configs
│   └── processor/   upstream feature-processing configs
├── harness/
│   ├── build_guidance.py  Data Pipelining features -> guidance parquet
│   ├── check_arms.py      asserts the arms are comparable
│   ├── evaluate.py        InvestorBench-protocol scoring + contrasts
│   ├── test_evaluate.py   checks the scorer against a replica of the env
│   └── check_templates.py Stage 0: offline prompt and lookahead checks
├── tools/           upstream data download scripts (unmodified) + echarts 5.4.3
├── datasets/        built inputs (gitignored)
├── workdir/         run outputs (gitignored)
└── main.py          upstream entry point, two lines changed
```

`finagent/utils/file_utils.py::get_project_root()` resolves to this `agent/`
directory, which is why `res/`, `configs/` and `datasets/` sit here rather than
at the repository root. Do not move `finagent/` without re-checking that.

## Setup

```bash
# 1. Environment. Python 3.10 — upstream pins it, and pandas_ta is unhappy
#    on newer versions.
conda create -n finagent python=3.10
conda activate finagent

# 2. Platform prerequisite for the news scraping path.
#    linux: apt-get update && apt-get install -y libmagic-dev
#    macOS: pip install python-magic-bin==0.4.14

# 3. FAISS. Try pip first; fall back to conda if the wheel is unavailable.
pip install faiss-cpu || \
  conda install -c pytorch faiss-cpu=1.7.4 mkl=2021 blas=1.0=mkl

# 4. Everything else.
pip install -r requirements-agent.txt
playwright install          # + `playwright install-deps` on linux

# 5. Keys.
cp .env.example ../.env     # then fill it in; ../.env is gitignored
```

Verify the install before touching anything else:

```bash
python -c "import finagent.registry, faiss, mmengine, pyecharts; print('imports OK')"
python harness/check_arms.py
```

## Prompts and the Stage 0 check

The upstream release shipped no prompt templates. They have been rebuilt from
Appendix F of the paper under `res/prompts/`: 10 templates, 27 partials (24
transcribed, 3 authored), the trader profiles and the SPY metadata.
[`res/prompts/template/README.md`](res/prompts/template/README.md) lists every
change from the printed text.

**Stage 0** checks them offline, with no API calls:

```bash
python harness/check_templates.py                     # exit 0 = no FAIL
python harness/check_templates.py --show valid/decision   # read one resolved prompt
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

| | rule | with gpt-4o-2024-08-06 (cutoff 2023-10-01) |
|---|---|---|
| evaluation start | first day of the month after the model's knowledge cutoff | 2023-11-01 |
| evaluation end | last date every bundle feature has data | 2026-08-12 (GDELT tone ends here until the backfill) |
| training | the 12 months ending at least one calendar month before evaluation | 2022-10-01 → 2023-10-01 |

Why each one:

- **After the cutoff.** A model scored on a period it read about in pretraining
  can trade from memory. That inflates every arm and, worse, gives it no reason
  to use the guidance. Training may sit before the cutoff.
- **The gap.** Training reflections are written with 14 trading days of
  hindsight and are retrieved during evaluation, so evaluation must start at
  least 16 business days after training ends (Stage 0 enforces it; here 22).
- **Length.** The bootstrap resamples 4-week blocks. This window (~700 trading days) gives about
  35 of them.

gpt-4o is **provisional, for smoke-testing**. If the scored runs use another
model, recompute all three rows from that model's cutoff.

## Running

```bash
# Build the treatment input from the pipeline's feature matrix. Dates come from
# the treatment config; sentiment cut points from its training window only.
python harness/build_guidance.py            # --config to use another experiment config

# Download prices and news for the agent (both arms use these identically).
python tools/download_prices.py --config configs/downloader/prices/<cfg>.py
python tools/download_news.py   --config configs/downloader/news/<cfg>.py
python tools/data_process.py

# Confirm the arms are still comparable, then run both.
python harness/check_arms.py
python main.py --config configs/exp/trading/SPY.py
python main.py --config configs/exp/trading/control_SPY.py
```

Score every finished run against buy-and-hold:

```bash
python harness/evaluate.py            # writes workdir/evaluation/report.md
python harness/test_evaluate.py       # the evaluator's own checks
```

## Evaluation: InvestorBench protocol

Runs are scored by [`harness/evaluate.py`](harness/evaluate.py) using the
protocol of Li et al. (2025), *INVESTORBENCH* (ACL 2025):

- **Metrics** (their Appendix B): Cumulative Return (CR %), Sharpe Ratio (SR),
  Annualized Volatility (AV %), Maximum Drawdown (MDD %) on daily log returns.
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

- **Temperature.** InvestorBench fixes 0.6. `finagent/provider/provider.py`
  hardcodes `temperature=1.0` and nothing overrides it. Matching them means
  patching the vendored provider, which should be recorded in `VENDOR.md` first.
- **Seed.** The same function hardcodes `seed=42`. Repeats that don't vary it
  may be one run duplicated, and the bootstrap would then treat LLM variability
  as zero. The evaluator warns when an arm's runs share identical value paths.
- **Per-run tags.** `memory.tag`, `plots.tag` and `dataset.tag` are fixed when
  the config is parsed. Overriding only the top-level `tag` gives each repeat a
  separate records folder but a *shared* memory folder, which would contaminate
  runs. Each repeat needs all four tags set to `<ASSET>_<arm>_run<k>`.
- **Operating costs.** The abstract promises returns net of "trading and
  operating costs". The evaluator deducts trading costs only. API spend per run
  is not small next to a $10k book, so decide whether to deduct it or report it
  separately.
- **Name collision.** FinAgent's own `finagent/metrics/metrics.py` uses `CR` for
  the *Calmar* ratio, and its `SR` scales with √(days in sample). Don't mix its
  numbers with these.

## Data coverage in the study window

Measured over 2022-10-01 to 2026-08-12 (1,412 days, training plus evaluation).
Every feature in the frozen bundle is at 95% or better:

| feature | coverage |
|---|---|
| `overall_confidence_index`, `fear_greed_ratio`, `asset_spectrum_zscore`, the three composites | 100.0% |
| `gdelt_bq_avg_tone` | 98.8% |
| `valence_mean`, `energy_mean`, `chart_turnover` | 95.8% |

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

1. **Model IDs.** `configs/openai_config.json` and both experiment configs
   currently pin `gpt-4o-2024-08-06` everywhere, provisionally for smoke-testing.
   The reflection modules send rendered charts, so their model must be
   vision-capable.
2. **The feature bundle.** `BUNDLE` in `harness/build_guidance.py`.
3. **The verbalisation.** How numeric features become prose. This is the one
   place analyst judgement enters the treatment.
4. **Asset and date range.** `SPY`, with dates derived from the model's
   knowledge cutoff by the rule in "Choosing the dates". Freeze the rule, not
   just the dates it produced for gpt-4o.
5. **Whether the auxiliary strategy agents are active.** FinAgent's own
   ablation (paper Table 5) shows they *reduced* crypto return by 21%. Running
   without them isolates our guidance more cleanly.
6. **Repetitions.** The abstract promises repeated runs to characterise
   variability; LLM sampling is the dominant noise source.
