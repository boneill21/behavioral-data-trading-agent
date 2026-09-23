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
├── res/             prompt templates — MUST BE AUTHORED, see "Blocker" below
├── configs/
│   ├── openai_config.json        provider + model IDs
│   ├── exp/trading/SPY.py         treatment arm
│   ├── exp/trading/control_SPY.py control arm
│   ├── downloader/  upstream price/news download configs
│   └── processor/   upstream feature-processing configs
├── harness/
│   ├── build_guidance.py  Data Pipelining features -> guidance parquet
│   └── check_arms.py      asserts the arms are comparable
├── tools/           upstream data download scripts (unmodified)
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

## Blocker: the prompt templates are not in the upstream release

The configs reference ten HTML templates under
`res/prompts/template/{train,valid}/trading/`, and those reference roughly two
dozen `<iframe name="...">` partials. **The upstream repository contains zero
`.html` files.** `read_resource_file()` will raise `FileNotFoundError` on the
first step until they exist.

They are recoverable: Appendix F of the paper (pages 17–31) prints them
verbatim, including the system content, task descriptions, the
`market_intelligence_effects` block, the per-module prompts, and the XML output
formats. Reconstructing them is mechanical but it is the single largest
remaining build task, and it must be done before any run.

The guidance slot itself needs no new template — `$$guidance$$` is populated by
`prompt/helper.py` and appears inside the decision template's
`decision_guidance_trading` partial.

## Running

```bash
# Build the treatment input from the pipeline's feature matrix.
python harness/build_guidance.py --asset SPY --start 2023-05-01 --end 2026-09-09

# Download prices and news for the agent (both arms use these identically).
python tools/download_prices.py --config configs/downloader/prices/<cfg>.py
python tools/download_news.py   --config configs/downloader/news/<cfg>.py
python tools/data_process.py

# Confirm the arms are still comparable, then run both.
python harness/check_arms.py
python main.py --config configs/exp/trading/SPY.py
python main.py --config configs/exp/trading/control_SPY.py
```

## Data coverage in the study window

Measured over 2023-05-01 to 2026-09-22 (1,241 days). Every feature in the frozen
bundle is at 95% or better:

| feature | coverage |
|---|---|
| `overall_confidence_index`, `fear_greed_ratio`, `asset_spectrum_zscore`, the three composites | 100.0% |
| `gdelt_bq_avg_tone` | 95.3% |
| `valence_mean`, `energy_mean`, `chart_turnover` | 95.2% |

Two decisions are baked into that table and should not be quietly undone:

**Use `gdelt_bq_avg_tone`, not `gdelt_avg_tone`.** The DOC API series is missing
all of 2023 and 2024 — 45% coverage here. The BigQuery series is a strict
superset (zero days where the API has tone and BigQuery does not). They are not
blended: different slices, different dispersion (sd 0.229 vs 0.143 across their
553 overlapping days, r=0.686), and splicing them would create a false regime
change at 2025-01. This matches the rule already stated in
`../Data Pipelining/dataCollection/backfills/gdelt_bq_backfill.py`.

**The live-collected sentiment path is effectively empty in this window.**

| feature | coverage |
|---|---|
| `vader_hist_sentiment_compound_mean` | 10.3% |
| `trend_topic_sentiment_compound_mean` | 1.9% |
| `finance_sentiment_compound_mean` | 1.8% |
| `youtube_sentiment_compound_mean` | 1.7% |
| `vader_sentiment_compound_mean` | 1.6% |

These began collecting around July 2026, so they cover the last weeks of the
window and nothing before. None belong in the bundle, and the study's news
signal rests entirely on GDELT. Say so in the paper rather than letting the
feature inventory imply four independent news sources.

### Remaining gaps in `gdelt_bq_avg_tone` (58 of 1,241 days)

```
2025-06-15 -> 2025-07-01   (17 days)
2026-08-13 -> 2026-09-22   (41 days)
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
   currently say `REPLACE_TEXT_MODEL` / `REPLACE_VISION_MODEL`. The reflection
   modules send rendered charts, so their model must be vision-capable.
2. **The feature bundle.** `BUNDLE` in `harness/build_guidance.py`.
3. **The verbalisation.** How numeric features become prose. This is the one
   place analyst judgement enters the treatment.
4. **Asset and date range.** `SPY` and 2023-05-01 onward are placeholders.
5. **Whether the auxiliary strategy agents are active.** FinAgent's own
   ablation (paper Table 5) shows they *reduced* crypto return by 21%. Running
   without them isolates our guidance more cleanly.
6. **Repetitions.** The abstract promises repeated runs to characterise
   variability; LLM sampling is the dominant noise source.
