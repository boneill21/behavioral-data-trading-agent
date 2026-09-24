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
complete diff is three lines:

```diff
-ROOT = str(Path(__file__).resolve().parents[2])
+ROOT = str(Path(__file__).resolve().parent)

-default=os.path.join(ROOT, "configs", "finagent", "exp", "trading", "AAPL.py")
+default=os.path.join(ROOT, "configs", "exp", "trading", "SPY.py")

-    kline_path = plots.plot_kline(state=state, info=info, save_dir=save_dir)
+    kline_path = plots.plot_kline(state=state, info=info, save_dir=save_dir, mode=mode)
```

The third is a **lookahead fix**. `finagent/plots/kline.py::plot_kline` cuts
the chart at today only when `mode != "train"`, but `PlotsInterface.plot_kline`
defaults `mode="train"` and the released `main.py` never passed it. So every
Kline image, including in evaluation, showed the next `look_forward_days`
(14) trading days to the vision model. Training charts still show them, by
design: the training templates are hindsight learning.
`harness/check_templates.py` fails if the argument is removed.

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

## Refreshing

`./refresh_vendor.sh` re-downloads the pinned commit and reports any drift
between upstream and our copy. It does not overwrite; it only reports.
