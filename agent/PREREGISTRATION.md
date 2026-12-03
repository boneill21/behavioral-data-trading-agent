# Pre-registration log

Decisions fixed before seeing the results they affect. Each entry is dated, and
git history shows when it was committed. To change a decision, add a new dated
entry giving the reason; do not edit an old one.

## 2026-11-03: knowledge-cutoff probe rule

Decided by Ben O'Neill. At this date `harness/cutoff_probe.py` had not been run
on any real model, so no answers had been seen.

**Purpose.** Evaluation must start after the model's memory of the market ends,
so it cannot trade from memory. Qwen3.8-27B publishes no knowledge cutoff, so the
probe estimates where its memory of SPY ends.

**Procedure.**
- Months 2022-03 to 2026-09 (55 months), one answer per month (`--samples 1`).
- The question in the script, asked from memory, with no date or price given.
- The route's normal settings (on Rocco: effort `xhigh`, temperature 1.0).
- True values: the `close` column of `datasets/price/SPY.parquet`.

**Rule.**
- A month is *remembered* if the answered close is within **2%** of the true
  month-end close **and** the up/down direction against the previous month is
  right. An answer of UNKNOWN is not remembered.
- The model's memory ends at the last remembered month of the last 3-month
  stretch in which **at least 2 months** are remembered.

**Why these values.** Measured on 56 months of SPY closes, the average monthly
move is 3.7%. A model knowing only last month's close, and flipping a coin on
direction, passes a single month 16% of the time and 2 of 3 months 6.9% of the
time. At 3% those figures are 25% and 15.6%; at 1%, 9% and 2.2%.

**Known limit.** The probe detects memory of precise prices only. A model can
fail it and still know the broad course of later events, so the result is the
earliest plausible end of its memory, not proof it knows nothing later.

**Not decided here.** How the result sets the study's dates. The current date
rule starts evaluation on the first day of the following month. Whether to keep
that rule if it leaves too few weeks is still open, and must be recorded here
before any scored run.

## 2026-11-03: probe result, study dates, effort and concurrency

Decided by Ben O'Neill, after seeing the probe's answers and before any FinAgent
run on this model. No trading returns from it had been seen.

**Model.** Stock Qwen3.8-27B, 4-bit (`unsloth/Qwen3.8-27B-GGUF`, file
`Qwen3.8-27B-UD-Q4_K_M.gguf`), llama.cpp build b11962, on Rocco. The server's
administrator switched to it from the uncensored checkpoint before the probe. The
vision file needed for chart images is not loaded yet; which file is used is to
be recorded here when it is.

**Registered result.** Under the rule fixed earlier today, memory ends at
**2023-04** (6 of 55 months remembered). That result stands as recorded. The
answers are in `results/cutoff_probe/2026-11-03_qwen38_27b_q4km/`.

**Why the dates do not follow it.** The rule under-detected memory, as its stated
limit allowed: it gives the earliest plausible end, and it left the dates open.
- From 2023-05 to 2025-01 the model gave a price for 13 of 21 months, with a median
  error of 4.1% and a maximum of 6.3%, and correlation 0.96 with the true closes.
  SPY rose from 416 to 602 over that span, so a model that stopped at 2023-04 would
  be off by a median 17% and up to 31%.
- The last price it gave is 2025-01 (0.3% off). From 2025-04 on it answered UNKNOWN
  to everything, through 2026-09, which it cannot know.
- With the 2% test alone, or at 5% or 7%, the boundary is 2025-01. This sensitivity
  check was made after seeing the answers. It informs this decision and does not
  replace the registered result.

Memory of SPY's price level is therefore treated as running through January 2025.
Later knowledge cannot be ruled out, since the probe tests price memory only.

**Dates.**
- Evaluation: 2025-02-01 to 2026-10-31 (91 weekly bars, 22 four-week blocks).
- Training: 2023-10-19 to 2024-10-19 (53 weekly bars), ending 105 days before
  evaluation, the minimum for its 14 weeks of hindsight.

The cost is a noisier estimate of B - A than the 39 blocks the earlier dates gave.

**Effort and concurrency.** Thinking effort `xhigh`. Up to four requests at once
across everything running, so two arms side by side at `--jobs 2` each. In a test
on made-up arithmetic tasks, four long `xhigh` requests each ran at about 25
tokens/s, against 39 for one alone. This choice rests on run time, not on returns.

**Known gaps in the behavioural data, from the frozen snapshot.** Training has
every feature on every day. In evaluation, music is present on 90.3% of days and
GDELT tone on 97.3%. The agent is told "unavailable" on 11 of the 91 weekly bars:
music for nine (2026-05-29 to 2026-07-24), GDELT for two (2025-06-20 and
2025-06-27).

**Still open before any scored run.** The news source, the number of arms and the
thesis text, the vision file, and the rest of the freeze list in the README.

## 2026-11-04: the market news both arms read

This fills the news source left open on 2026-11-03. Ben approved the rule below
after seeing weekly article counts and a sample of headlines and article text. No
returns were looked at, and no model has seen this news.

**Source.** Alpaca's news API (Benzinga's feed), articles tagged SPY, on a free
paper-trading key. 26,544 articles came back. Both arms read the same file.

**Rule** (`harness/fetch_news.py`):
1. Only articles with article text. About three in four items are one-line newsdesk
   headlines with no body.
2. The headline plus the first 2,000 characters of the body. The API's summaries
   have a median of 141 characters, too thin to summarise.
3. An article belongs to the first weekly bar whose close is at or after its
   original publication time, 16:00 New York, or 13:00 on the half days 2023-11-24,
   2024-11-29, 2025-07-03 and 2025-11-28.
4. An article edited after its bar's close is dropped.
5. Repeated headlines within a bar are dropped, keeping the earliest. Then at most
   20 per bar, evenly spaced by publication time.

**Result, frozen.** 3,173 articles on 159 bars, sha256 of the rows `ce8bcd0b0c1c...`
(`FROZEN_NEWS_SHA256`). Stage 0 and the build refuse anything else. Training has 20
on each of its 53 bars. Evaluation has 20 on 88 of its 91 bars, and 18, 19 and 16 on
2025-10-24, 2025-12-19 and 2026-01-02. The chosen article ids are in
`results/news/2026-11-04_alpaca_spy/`. The text is not committed, because Alpaca says
its data may not be redistributed.

**Limitations to state.**
- Dropping the headline-only items loses some data releases, unless a longer article
  in the selection covers them.
- Even spacing does not rank by importance, so some single-stock stories are in, and
  about 8% of the selection is two recurring market columns.
- Most articles are cut at 2,000 characters (3,099 of 3,173).
- Benzinga alone is one editorial source, and the SPY tag is theirs.
- FinAgent's paper used a different news source (FMP).

## 2026-11-04: three arms, and position sizing

Decided by Ben O'Neill, before any scored run. No model has run the full pipeline
with these prompts yet.

**Arms.** Three, plus buy-and-hold as the reference:
- control: no behavioural data
- data: the behavioural bundle
- thesis: the same bundle with a short account of Atwater's *The Confidence Map*

`data − control` stays the primary contrast. The thesis contrasts are secondary. The
arms differ only by `guidance_path` (`harness/check_arms.py`). The thesis text is not
frozen yet. It gets its own dated entry once Ben has approved it, and `run_arm.py`
refuses that arm until then.

**Position sizing, in all arms.** The agent names a target exposure of 0, 25, 50, 75
or 100% of portfolio value, in place of BUY, HOLD or SELL (`harness/target_exposure.py`):
- A different target trades whole shares at the bar's price to reach it, at the usual
  1 bp. Repeating the current target never trades, so drift is left alone.
- Every run starts flat. No shorting and no borrowing.
- Target 100 from flat buys what upstream's BUY did, and target 0 sells what its SELL
  did.

The decision prompt now asks for this target and states the current target and
exposure. Reflections see each past decision with its target. Those prompt edits
replace the BUY/HOLD/SELL wording of FinAgent's Appendix F templates.

**This departs from FinAgent and InvestorBench,** whose agents are all-in or all-out, so
results here do not test that agent as published. All arms and the evaluator's four
metrics are treated the same, and buy-and-hold is unchanged. The evaluator also
reports average exposure and yearly turnover, which do not affect which run is
reported.

**Run time.** Three arms need about 1.5 times the model calls of two. The server still
takes four requests at once across everything running.

## 2026-11-04: the thesis text for the third arm

Ben O'Neill approved the text in `res/thesis/atwater_confidence_map.txt`, 147 words,
sha256 `df0558e39c16...` (`FROZEN_THESIS_SHA256`). No model has read it, and no returns
were looked at. `run_arm.py` refuses any other text.

It goes in the decision prompt only, after the preamble and before the indicator
values, and adds about 180 tokens to each. Without it, arm C's guidance is identical
to arm B's.

**How it was written.** It was drafted from interviews with and reviews of Atwater,
plus the drafter's memory of *The Confidence Map*, not from the book's text, then
shortened from 246 words to limit prompt length. The thesis should cite the book and
state that this text is a paraphrase written for the study.

**Left out on purpose.** Any mapping from individual indicators to parts of the map,
so the agent decides that itself, and any trading rule or threshold.

## 2026-11-04: strategy agents and operating costs

Decided by Ben O'Neill, before any scored run.

**Strategy agents stay on, in all arms.** FinAgent's paper found they reduced crypto
return by 21% (Table 5), and turning them off would isolate the guidance more cleanly.
They stay on to keep the agent close to the published system, since position sizing
already changes its trading method.

**Operating costs are reported separately, not deducted.** The primary outcome is
therefore net of trading costs only. The model runs on Rocco's GPU rather than a paid
API, and embeddings cost little next to the $1M portfolio. The thesis should say this,
because the abstract promises returns net of "trading and operating costs".

## 2026-11-09: charts as text tables

Decided by Ben O'Neill, because Rocco still serves Qwen without its vision file and
no date for it has been given. No scored run has started.

**The change, in all arms.** The two reflection stages read their charts as text
tables instead of images (`chart_mode = "text"`, `harness/chart_text.py`):
- **Low-level reflection:** each weekly bar's open, high, low and close, with MA5 and
  the 5-week Bollinger Bands, the same indicators the Kline chart draws. Evaluation
  tables stop at this week, as the chart does.
- **High-level reflection:** each past week's Adj Close, the resulting trade, the
  target exposure and the cumulative return after it, the same rows the trading
  chart draws.

The prompt text that described the charts now describes the tables. The charts are
still drawn and saved, but no request carries an image, and the provider no longer
requires a vision file.

**This departs from FinAgent's paper,** which feeds these charts as images to a
multimodal model. The agent here gets the exact numbers instead of a picture of them.

**One mode for the whole study.** Whichever mode the scored runs start in is kept to
the end. Runs in different modes are never pooled or compared as the same agent.

## 2026-11-11: the server, and starting the scored runs straight after the pilot

Decided by Ben O'Neill. No scored run has started.

**The server.** Antonio Mastropaolo lent this study one of Rocco's GPUs (an L40S). Ben
serves the model on it with Antonio's llama.cpp build (b11962) and the same model file
(unsloth `Qwen3.8-27B-UD-Q4_K_M.gguf`), named "rocco", text only, 4 slots of 65,536
tokens each. Before the pilot, everything the server reports in /props and /v1/models
(model file, build, chat template, slots, context, default sampling) was compared with
the record of Antonio's server from 2026-11-04 and matched.

**Starting the scored runs.** If the GPU is still available when the short pilot ends,
the scored runs start without waiting for review, provided:
1. the pilot finishes, training and its one evaluation repeat. A run stops if a call is
   still incomplete after 3 tries, or if a decision is not a valid target, so finishing
   means every call eventually completed;
2. at most 10% of the pilot's calls needed a re-ask;
3. the offline checks pass (`check_templates.py`, `check_arms.py`).

If any of these fails, nothing starts until the pilot has been reviewed. Its returns are
not looked at either way. Its timings are reported, but they do not decide whether the
runs start.

**How they run.** The three arms run side by side, as planned: control with 2 evaluation
repeats at a time, data and thesis with 1 each, so at most four requests at once. After a
failure, an arm is restarted up to 8 times, 15 minutes apart, and resumes from its last
complete week. This covers server outages; it never changes the settings.

## 2026-11-12: answer limit and thinking effort, after a false start

Decided by Ben O'Neill. No returns were looked at.

**What happened.** The pilot passed on 2026-11-12 at 03:56 UTC (81 calls, none re-asked)
and the three arms started training. By 21 to 25 of 53 training weeks, the high-level
reflection was hitting the 16,384-token limit more and more often: in each arm's last 10
reflection calls, 6 (control), 7 (data) and 1 (thesis). That stage reads every past trade
as a table, so its prompt grew from about 2,700 to about 11,000 tokens, and its thinking
grew with it. Control's run had stopped once and data's twice after 3 cut-offs in a row.
The pilot, at 9 weeks, was too short to show this. The runs also took about half an hour
per weekly step, which projected 9 to 10 days for the study.

**The change, in all arms and all stages:**
- `max_tokens` 16,384 → 32,768 (counting thinking). Prompt and answer still fit the
  server's 65,536 tokens per slot.
- Thinking effort `xhigh` → `medium`, to bring the study back to a few days on a GPU
  that is on loan.
- Request timeout 20 → 60 minutes, so a full-length answer is not cut off by the clock.

**The false start is discarded.** All three arms start again from week 1. The stopped
runs are kept on Rocco as `workdir/trading_aborted_2026-11-12_xhigh_16k` and are never
scored, pooled or resumed. The 2026-11-03 decision on effort (`xhigh`) is superseded.
The pilot is not re-run: it showed that the pipeline works, and these settings change
only how long the model may think.

## 2026-11-13: re-asking a low-level reflection with a misnamed field

Decided by Ben O'Neill. No returns were looked at.

**What happened.** Thesis run 1 stopped at evaluation week 32 (2025-09-19). Qwen's low-level
reflection named one of its three reasoning fields `large_term_reasoning` instead of
`long_term_reasoning`. Upstream FinAgent checks only the answer's top-level fields, so the
answer was accepted, and the run crashed on the next line, which reads the field. The
answer is added to memory only after that line, so it never reached the agent's memory.

**The change, in all arms.** `harness/answer_checks.py` checks all three reasoning fields.
An answer missing one is asked again with a new seed, at most 3 times, as an answer missing
a top-level field already is. Every other answer is untouched, so no step that has already
run would have gone differently. No other stage reads fields nested inside an answer.

**Rollout.** Processes already running keep the code they started with. Every run started
or resumed from now on uses the check, including thesis run 1, which resumes from its last
complete week. A run already in progress that hits the same slip stops as before and
resumes with the check.

## 2026-12-03: the tracing study: cases, judge and analysis

Decided by Ben O'Neill, before any case has been judged or labeled. The judge prompt was
developed on 34 records that are not cases (19 training-window changes of target and 15
evaluation weeks without a change); no case was shown to the judge or read for labeling.

**Cases.** A case is an executed evaluation week in which the target exposure changed, the
opening trade of each run counting as a change from 0%. It is *good* if the target rose and
SPY's log return over the following week was positive, or the target fell and that return was
negative; otherwise it is *bad*. Weeks with no change are not cases. All cases are judged: 336
in the 15 runs (185 good, 151 bad; 103 control, 139 data, 94 thesis), 15 of them opening trades.
`harness/trace_cases.py` builds the table and refuses one that does not reproduce these counts.

**What the judge reads.** `harness/trace_trajectories.py` extracts each case's decision call,
linked to its logged call by the prompt hash. `harness/trace_judge.py` renders it with the
target before and after, the market intelligence, the guidance section (the mood block, or
"no guidance"), the strategy signals, the account state, the agent's thinking and its final
answer. The price analysis and the past reflections are left out, and dates and the years
2022-2027 are replaced by placeholders. The judge is not told the arm, the run, the label or
the market's direction.

**The judge.** Claude Sonnet 5.5 (`claude-sonnet-5-5`, effort medium), run through the Claude
Code CLI 2.1.302 in print mode with safe mode, no tools and no MCP servers, one fresh call per
case from an empty folder. Its system prompt is `harness/trace_judge_prompt.txt`, SHA-256
`3c5ecdb63ca393949789ac997e37ccc92f668195849722c2f06ec09add4654dc`, and its answer must fit the
schema in `trace_judge.py`: mood_role (decisive, contributing, outweighed, dismissed,
not_mentioned), mood_reading, mood_agrees_with_change, primary_driver, signals_cited, one to
three verbatim quotations, and a rationale. An answer whose quotations do not appear in the
agent's reasoning or answer, or that does not fit the schema, is asked again, at most 3 times
in all; a case with no accepted answer is reported as unlabeled. Every case is judged twice
(passes 1 and 2) with the same prompt and model. Pass 1 gives the reported labels; pass 2
measures their stability.

**The person's labels.** A random subset of 48 cases, 8 for each arm and label (seed
20261203), is labeled by Ben O'Neill with the same fields, blind to whether the case is good or
bad, to the market's next week and to the judge's answer. Only then is the
judge's label shown and any change of mind recorded separately. Agreement on mood_role is
reported as Cohen's kappa on the blind labels.

**Analysis.**
1. Main: in the data and thesis arms, the share of good cases and of bad cases whose
   mood_role is decisive or contributing, and their difference, with a 95% interval from a
   bootstrap that resamples runs within the arm and cases within run (10,000 draws, seed
   20261203).
2. The control arm as a check on the judge: the share of control cases with any mood_role
   other than not_mentioned or any signal cited. Each such case is read before it is counted
   as a judge error, since the agent can write about mood it read in the news.
3. Descriptive: primary_driver by arm and label; signals_cited by arm and label; in the mood
   arms, mood_agrees_with_change by label; the thesis arm's use of the map.
4. Stability: agreement of passes 1 and 2 on mood_role and primary_driver (Cohen's kappa).
All of these describe what the written reasoning credits, not what caused a decision.
