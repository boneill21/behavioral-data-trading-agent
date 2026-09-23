# Prompt templates — TO BE AUTHORED

These directories are empty because **the upstream FinAgent release ships no
prompt templates**. The TradeMaster repository contains zero `.html` files;
`read_resource_file()` in `finagent/utils/file_utils.py` will raise
`FileNotFoundError` until they exist here.

## What is needed

`finagent` resolves each path from the experiment config. Ten files, five per
mode:

```
train/trading/latest_market_intelligence_summary.html
train/trading/past_market_intelligence_summary.html
train/trading/low_level_reflection.html
train/trading/high_level_reflection.html
train/trading/decision.html
valid/trading/   ... the same five
```

Each is an HTML document whose `<div class="message" role="system|user">`
blocks become chat messages, parsed by `finagent/prompt/custom.py::to_message`.
`<p>` tags become text content; `<img src="...">` tags become base64 image
content (this is how the Kline and trading charts reach the vision model).
`$$name$$` placeholders are substituted from the params dict, and
`<iframe name="..."></iframe>` tags pull in shared partials.

## Source

Appendix F of the paper prints every template and partial verbatim — Zhang et
al. (2024), "A Multimodal Foundation Agent for Financial Trading",
KDD '24, pages 17–31; arXiv:2402.18485 — the system content,
task descriptions, `market_intelligence_effects`, the Kline-chart description,
the per-module prompts, and the XML output formats. Reconstruction is
mechanical transcription, not design.

## One thing to get right

The decision template must include the guidance partial, because that is where
this study's treatment enters:

```html
<iframe name="decision_guidance_trading"></iframe>
```

which renders (Appendix F.4, "Decision-making Guidance"):

```html
<div class="guidance">
  <p class="placeholder">As follows are the professional investment guidances,
  including headlines, content, and market sentiment.
  <br>$$guidance$$
  </p>
</div>
```

`$$guidance$$` is populated by `finagent/prompt/helper.py::prepared_tools_params`
from the parquet written by `harness/build_guidance.py`. If this partial is
omitted from the decision template, the treatment arm will run without ever
showing the agent the behavioural data — and it will look like a clean null
result.
