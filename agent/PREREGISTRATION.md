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
