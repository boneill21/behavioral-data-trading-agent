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
