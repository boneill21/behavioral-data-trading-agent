# Prompt resources

FinAgent's prompts are HTML documents. The upstream release shipped none of
them (the TradeMaster repository contains zero `.html` files). Everything under
`res/prompts/` was reconstructed from Appendix F of Zhang et al. (2024), "A
Multimodal Foundation Agent for Financial Trading", KDD '24, pages 15–31
(arXiv:2402.18485).

**Validate after any edit:** `python harness/check_templates.py` (Stage 0 — no
API calls). `--show valid/decision` prints the resolved text of one prompt.

## Inventory

| path | what | count |
|---|---|---|
| `template/{train,valid}/trading/*.html` | the five per-step prompts, once per mode | 10 |
| `module/trading/*.html` | iframe partials, keyed by filename | 27 |
| `trader/*.txt` | trader preference profiles | 2 |
| `asset_infos/exp_etfs.json` | per-symbol metadata (SPY) | 1 |

Of the 27 partials, **24 are transcribed** from the paper and **3 are authored**:

| authored partial | why |
|---|---|
| `decision_state_description_trading` | referenced by the paper's decision template (line 54) but never printed. It shows price, CASH and POSITION, which rule 9 of the decision prompt needs. |
| `low_level_reflection_price_change_description_trading` | the evaluation-mode variant, with every future-return term removed |
| `low_level_reflection_prompt_trading` | the evaluation-mode variant, with "shift in trend from the past to the future" replaced by "You do not know future prices" |

The trader profiles and the SPY entry are also authored; the paper prints
neither.

## Changes from the printed text

Transcription is verbatim, including the paper's prose typos ("movments",
"reasoing", "neurtal", "processs"), so it can be audited line by line against
the PDF. Three changes, each fixing a defect:

1. **`market_intelligence_past_summary_prompt_trading`: `class="text"` →
   `class="placeholder"`.** As printed, the paragraph contains `$$asset_name$$`
   and `$$asset_symbol$$`, but only `placeholder` paragraphs are substituted,
   so the model received the literal `$$` text. Stage 0 caught this in the
   verbatim transcription.
2. **`low_level_reflection_prompt_with_next_trading`: `"long_term_reasonig"` →
   `"long_term_reasoning"`.** A model that follows the misspelt key produces
   XML that parses but then raises `KeyError` in
   `prompt/helper.py::prepare_low_level_reflection_params`.
3. **`low_level_reflection_task_description_trading`,
   `decision_task_description_trading`: "a company" / "This corporation" →
   `$$asset_type$$`.** The other two task descriptions already use it, and the
   study trades an ETF.

## Train vs. evaluation templates

Only `low_level_reflection.html` differs between `train/` and `valid/`:

| | train (hindsight learning) | valid (evaluation) |
|---|---|---|
| price-change description | past **and next** 1/7/14-day returns | past only |
| prompt | "shift in trend from the past to the future" | "You do not know future prices" |

`finagent/prompt/trading/low_level_reflection.py:70-72` computes the next
1/7/14-day returns **in both modes**. The evaluation template leaving out the
`*_next_*` keys is the only thing that stops them reaching the model.
Stage 0 fails if any `valid/` template uses one. This matches InvestorBench's
protocol: the warm-up sees next-day movement, the test period does not.

Two more lookahead paths sit outside the templates, and Stage 0 checks both:

- **The Kline chart image.** `finagent/plots/kline.py` only cuts the chart at
  today when `mode != "train"`, and the released `main.py` never passed `mode`.
  So every chart, in both modes, showed the next 14 trading days. Fixed in
  `main.py` (`mode=mode`); see `VENDOR.md`.
- **Training memory.** Training-mode reflections are written with 14 trading
  days of hindsight and are retrieved during evaluation. If training ends the
  day evaluation starts, the agent opens evaluation knowing its first two
  weeks of prices. The configs need a gap of about one calendar month.

## Rules FinAgent enforces silently

None of these produce an error at runtime. The prompt is just wrong. Stage 0
checks each one.

- `$$key$$` is substituted only inside `<p class="placeholder">` or as a whole
  `<img src="$$key$$">`. Anywhere else it's sent literally.
- A `$$key$$` with no matching parameter is sent literally. If any key in a
  paragraph is `None`, the whole paragraph stays unsubstituted. `sentiment` is
  always `None`, and `trading_path` is `None` on the first step, so it only
  works in `<img>`.
- Only the first `<p>` of the system div is sent. `<p>` and `<img>` outside a
  `role=` message div are dropped.
- Iframes inside a partial are never resolved.
- Partials are keyed by filename across all subdirectories. A duplicate name
  silently replaces the other.
- Each output format must name the keys its parser requires: `decision` →
  `action`, `reasoning`; low-level reflection → `reasoning` (with
  `short/medium/long_term_reasoning`) and `query`; and so on.

## The partial the treatment depends on

`decision.html` includes `<iframe name="decision_guidance_trading">`, which
renders `$$guidance$$`. In the control arm that's `"There is no guidance
today."`. In the treatment arms it's the text `harness/build_guidance.py`
writes. Note the framing: the paper labels this slot "professional investment
guidances", and rules 4 and 8 of the decision prompt tell the agent to weigh
it, and to lean on it when news is mixed.
