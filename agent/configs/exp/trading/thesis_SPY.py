# THESIS ARM — behavioural guidance supplied with the Atwater thesis text.
#
# The control arm is control_SPY.py. The two files must be IDENTICAL except for
# `guidance_path`. `agent/harness/check_arms.py` enforces that; run it before
# every experiment.
#
# Adapted from upstream configs/finagent/exp/trading/AAPL.py. The upstream
# model pins (gpt-4-1106-preview, gpt-4-vision-preview) are retired.
#
# MODEL: stock Qwen3.8-27B, 4-bit (unsloth GGUF), served on Rocco by llama.cpp
# (harness/rocco_provider.py), thinking on;
# Gemini 3.8 Flash on OpenRouter is the alternative route (`route` below).
# Both reflection modules send chart images, so the server must have a vision
# file loaded; the provider stops the run if it does not.
# Dates: Qwen's memory of SPY's price level runs to about January 2025 (the
# cutoff probe; PREREGISTRATION.md). Evaluation starts after it, and ends where
# the frozen feature matrix does.
#
# ONE STEP = ONE TRADING WEEK. Every row the agent sees is a weekly bar stamped
# with the week's last trading day, and it decides after that close. All the
# horizons and windows below count weekly bars. harness/build_weekly.py builds
# the weekly inputs (datasets/weekly/) from the daily ones.

root = None
selected_asset = "SPY"
asset_type = "exchange-traded fund"
workdir = "workdir/trading"
tool_params_dir = "res/strategy_record/trading"
tool_use_best_params = True
tag = f"{selected_asset}_thesis"

# $1M so one SPY share (~$760) is a negligible slice of the portfolio, and
# 1 bp per trade, about SPY's real cost (sub-cent spread, regulatory fees on
# sales, negligible impact). The released AAPL config used $10k and 10 bp.
initial_amount = 1e6
transaction_cost_pct = 1e-4

bar = "week"
periods_per_year = 52

trader_preference = "aggressive_trader"
# Training ends 15+ weeks before evaluation: training reflections see the next
# 14 weeks (long_term_next_date_range), so a shorter gap would let evaluation
# retrieve memories written with sight of its own prices (Stage 0 checks this).
train_start_date = "2023-10-19"
train_end_date = "2024-10-19"
valid_start_date = "2025-02-01"
valid_end_date = "2026-10-31"

# Weekly horizons: a week, about a month, about a quarter. The released daily
# config used 1, 7 and 14 trading days. 14 is kept as the long horizon and the
# window: FinAgent computes its four strategy signals on the look_back + 1 rows
# the chart shows, and three of them need 15 rows before they signal at all.
short_term_past_date_range = 1
medium_term_past_date_range = 4
long_term_past_date_range = 14
short_term_next_date_range = 1
medium_term_next_date_range = 4
long_term_next_date_range = 14
look_forward_days = long_term_next_date_range
look_back_days = long_term_past_date_range
previous_action_look_back_days = 14
top_k = 5

# Rocco serves Qwen without its vision file, so the two reflection stages read
# their charts as text tables (harness/chart_text.py, the *_text.html
# templates). For images, set "image" and drop _text from the four paths below.
chart_mode = "text"

train_latest_market_intelligence_summary_template_path = "res/prompts/template/train/trading/latest_market_intelligence_summary.html"
train_past_market_intelligence_summary_template_path = "res/prompts/template/train/trading/past_market_intelligence_summary.html"
train_low_level_reflection_template_path = "res/prompts/template/train/trading/low_level_reflection_text.html"
train_high_level_reflection_template_path = "res/prompts/template/train/trading/high_level_reflection_text.html"
train_decision_template_path = "res/prompts/template/train/trading/decision.html"

valid_latest_market_intelligence_summary_template_path = "res/prompts/template/valid/trading/latest_market_intelligence_summary.html"
valid_past_market_intelligence_summary_template_path = "res/prompts/template/valid/trading/past_market_intelligence_summary.html"
valid_low_level_reflection_template_path = "res/prompts/template/valid/trading/low_level_reflection_text.html"
valid_high_level_reflection_template_path = "res/prompts/template/valid/trading/high_level_reflection_text.html"
valid_decision_template_path = "res/prompts/template/valid/trading/decision.html"

dataset = dict(
    type="Dataset",
    root=root,
    price_path="datasets/weekly/price",
    news_path="datasets/weekly/news",
    guidance_path="datasets/weekly/guidance_thesis",   # <<< THE ONLY LINE THAT DIFFERS
    sentiment_path=None,
    economics_path=None,
    interval="1w",
    assets_path="configs/_asset_list_/exp_etfs.txt",
    workdir=workdir,
    tag=tag,
)

train_environment = dict(
    type="EnvironmentTrading",
    mode="train",
    dataset=None,
    selected_asset=selected_asset,
    asset_type=asset_type,
    start_date=train_start_date,
    end_date=train_end_date,
    look_back_days=look_back_days,
    look_forward_days=look_forward_days,
    initial_amount=initial_amount,
    transaction_cost_pct=transaction_cost_pct,
    discount=1.0,
)

valid_environment = dict(
    type="EnvironmentTrading",
    mode="train",
    dataset=None,
    selected_asset=selected_asset,
    asset_type=asset_type,
    start_date=valid_start_date,
    end_date=valid_end_date,
    look_back_days=look_back_days,
    look_forward_days=look_forward_days,
    initial_amount=initial_amount,
    transaction_cost_pct=transaction_cost_pct,
    discount=1.0,
)

plots = dict(type="PlotsInterface", root=root, workdir=workdir, tag=tag)

memory = dict(
    type="MemoryInterface",
    root=root,
    symbols=None,
    memory_path="memory",
    embedding_dim=None,
    max_recent_steps=5,
    workdir=workdir,
    tag=tag,
)

# THE MODEL ROUTE, the same in both arms (check_arms.py). Change `route` in both
# files to switch; run_arm.py refuses to continue a run made on another route.
#   rocco       Qwen3.8-27B on Rocco, thinking effort medium (xhigh until
#               2026-11-12; PREREGISTRATION.md).
#               The server calls any model "rocco"; served_file pins the weights.
#               Sampling: Qwen's recommendation for thinking mode.
#   openrouter  Gemini 3.8 Flash through OpenRouter (OPENROUTER_API_KEY). Its
#               catalog entry takes temperature, top_p and seed but not top_k or
#               min_p, and offers effort low/medium/high; 1.0 and 0.95 are
#               Gemini's own defaults.
# Its knowledge cutoff differs from Qwen's, so the dates below would differ too.
route = "rocco"
routes = dict(
    rocco=dict(backend="rocco", base_url="http://127.0.0.1:18000/v1", model="rocco",
               served_file="Qwen3.8-27B-UD-Q4_K_M.gguf",
               reasoning_effort="medium", temperature=1.0, top_p=0.95, top_k=20, min_p=0.0),
    openrouter=dict(backend="openrouter", model="google/gemini-3.8-flash",
                    reasoning_effort="high", temperature=1.0, top_p=0.95, top_k=None, min_p=None),
)
# Every stage asks for the route's model; RoccoProvider refuses any other name.
llm_model = routes[route]["model"]
latest_market_intelligence_summary = dict(
    type="LatestMarketIntelligenceSummaryTrading", model=llm_model)
past_market_intelligence_summary = dict(
    type="PastMarketIntelligenceSummaryTrading", model=llm_model)
low_level_reflection = dict(
    type="LowLevelReflectionTrading",
    model=llm_model,
    short_term_past_date_range=short_term_past_date_range,
    medium_term_past_date_range=medium_term_past_date_range,
    long_term_past_date_range=long_term_past_date_range,
    short_term_next_date_range=short_term_next_date_range,
    medium_term_next_date_range=medium_term_next_date_range,
    long_term_next_date_range=long_term_next_date_range,
    look_back_days=long_term_past_date_range,
    look_forward_days=long_term_next_date_range,
)
high_level_reflection = dict(
    type="HighLevelReflectionTrading",
    model=llm_model,
    previous_action_look_back_days=previous_action_look_back_days,
)
decision = dict(type="DecisionTrading", model=llm_model)

# harness/rocco_provider.py, with the route's settings. run_arm.py sets
# provider.seed to the repeat number. max_tokens counts thinking. On Rocco
# itself use provider.base_url=http://127.0.0.1:8000/v1; 18000 is the laptop
# tunnel. Embeddings on either route: OpenAI's emb_model in openai_config.json.
provider = dict(type="RoccoProvider", embedding_cfg_path="configs/openai_config.json",
                seed=42, max_tokens=32768, timeout=3600.0, require_vision=chart_mode == "image",
                **routes[route])
