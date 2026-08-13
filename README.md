# consumer-regime-detection

Daily/weekly data pipeline that collects consumer-mood signals — Spotify chart activity, news, search trends, financial-news sentiment, and a set of behavioral/economic proxies — and tests whether they can **predict next week's market regime**, where the regime is defined from realized asset prices.

## Why

Consumer sentiment is usually measured by survey, on a lag. This project asks whether the traces people leave incidentally — what they stream, search, post, and read — carry the same signal earlier, and whether that signal is strong enough to anticipate how capital actually behaves.

The question is posed as a supervised prediction problem with a strict separation between the two sides:

- **Features** (`sources/` -> `features/`) — alternative data only. Everything is observable **at** prediction time.
- **Labels** (`labels/`) — realized asset prices only. Describes the week **after** the features, so it is unknown at prediction time.

The regime taxonomy follows Peter Atwater's *The Confidence Map*, which reads confidence on two independent axes rather than as a single scalar: **certainty** (how predictable the future feels) and **control** (how much agency people feel over outcomes). Each axis is measured from realized prices — certainty as rotation along a fixed risk ladder, control as volatility-normalized dispersion across sectors — giving four quadrants plus a baseline.

That feature/label boundary is enforced structurally, as a directory boundary, because it blurred once during design: market data is genuinely useful as a *predictor*, and letting any of it cross into the feature side would quietly turn the research question into a tautology.

**Status:** collection, feature engineering, and label construction are built and validated. The model in `model/` still implements the earlier unsupervised design and has **not** yet been migrated to train against these labels — see Roadmap.

## What it collects

Each data source is independent and answers a different question. Nothing is joined at collection time — sources are combined later, by date, once there's enough history to analyze.

| Source | Question it answers | Cadence |
|---|---|---|
| `sources/spotify_source.py` | What songs are popular (US + World Top 50), with audio features (energy/danceability/loudness/valence — each consolidated from real API + NLP estimates into one `_final` column — plus tempo where the real API is available) | Daily snapshot |
| `sources/trends_source.py` | What's trending in Google search, generally | Daily snapshot |
| `sources/news_source.py` | What's in the news, generally (APITube top headlines) | Daily snapshot |
| `sources/finance_news_source.py` | What's moving financial markets (marketaux) | Daily snapshot |
| `sources/youtube_source.py` | What's popular in video (YouTube's own most-popular chart) | Daily snapshot |
| `sources/market_source.py` | **Label side, not a feature.** Daily total-return prices for the 6 risk-ladder rungs, 11 SPDR sectors, and `^SKEW` — the raw material for the regime ground truth | Manual/occasional |
| `sources/sentiment_proxies_source.py` | 7 behavioral/economic mood indices (Fear-Greed spectrum, fat/sugar cravings, escapism, dating-app isolation, divorce/birth-rate confidence, wedding confidence, fitness spending) derived from fixed Google Trends keyword baskets, plus 4 cross-feature composites | Weekly time series (~5 years back) |

Sentiment on text (news headlines, financial-news descriptions) is scored two ways: the provider's own sentiment score where available, and independently via VADER (`sources/sentiment.py`) — both are kept, since they sometimes disagree.

Every source is deliberately **not** filtered to specific artists or tracks — the goal is a general public-mood signal to compare against chart movement, not a "this artist's press coverage" column bolted onto each track.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m textblob.download_corpora   # one-time, needed for lyrics-based sentiment estimation
```

Copy `.env.example` to `.env` (or create `.env` directly) and fill in:

```
SPOTIFY_CLIENT_ID=...          # required — https://developer.spotify.com/dashboard
SPOTIFY_CLIENT_SECRET=...      # required
GENIUS_ACCESS_TOKEN=...        # optional — enables lyrics-based NLP feature estimation
LASTFM_API_KEY=...             # optional — enables genre-tag-based feature estimation
APITUBE_API_KEY=...            # required for news_source.py — https://apitube.io
MARKETAUX_API_KEY=...          # required for finance_news_source.py — https://www.marketaux.com
YOUTUBE_API_KEY=...            # required for youtube_source.py — https://console.cloud.google.com/apis/credentials
```

`trends_source.py` and `sentiment_proxies_source.py` need no API key.

## Usage

Run everything (all sources, concurrently):

```bash
python build_dataset.py
```

Run a single source standalone:

```bash
python -m sources.trends_source
python -m sources.news_source
python -m sources.finance_news_source
python -m sources.youtube_source
python -m sources.sentiment_proxies_source
python -m sources.spotify_source
```

(Standalone modules must be run with `-m` from the repo root — they use package-relative imports, so `python sources/trends_source.py` will fail.)

Run the historical backfills (one-time/occasional, not part of `build_dataset.py` — see each module's docstring):

```bash
python -m sources.trends_backfill    # Google Trends to 2004 (RAW, monthly beyond ~5y — see caveats)
python -m sources.trends_stitch_backfill --report   # weekly mood proxies past Google's 5-year wall: show stitch diagnostics, don't write
python -m sources.trends_stitch_backfill            # ...then merge into sentiment_proxies_weekly.csv
python -m sources.news_backfill      # GDELT daily news tone/volume via the DOC API (LEGACY — severely rate-limited, prefer BigQuery below)
python -m sources.gdelt_bq_backfill --dry-run   # GDELT tone via BigQuery: estimate query cost first, no quota used
python -m sources.gdelt_bq_backfill             # ...then run it (needs a GCP project — see the module docstring)
python -m sources.kaggle_charts_ingest --input path/to/charts_songs_daily.csv
    # Ingests a Kaggle Spotify-charts CSV (2017-2026 daily top-200 per
    # country) into this project's schema, filtered to US top-50. Needs a
    # free Kaggle account; see the module docstring for the download step.
python -m sources.track_feature_cache --seed         # harvest measured tracks into the reusable cache (no network)
python -m sources.track_feature_cache --apply data/top50_kaggle_ingested.csv   # fill audio features from cache
python -m sources.track_feature_cache --estimate --limit 200                    # estimate uncached tracks (needs API keys)
python -m sources.spotify_backfill --input path/to/top50.csv --region US
    # Ingests a third-party historical Spotify Top-50 CSV (see the module's
    # docstring for the exact expected shape/source) into this project's
    # schema, running the same NLP feature estimation used for live rows.
    # Resumable — progress checkpoints to data/.spotify_backfill_checkpoint.csv
    # every 10 tracks, so a crash/hang/Ctrl-C doesn't lose completed work.
```

Runs entirely unattended on a daily schedule via
`.github/workflows/daily-collection.yml` (GitHub Actions cron, plus manual
`workflow_dispatch`) — it runs `build_dataset.py` and commits any new CSVs
back into `data/`, which is why `data/` is tracked in git rather than
gitignored. See that workflow file for required repo secrets.

Once collection has produced data, turn the raw per-item snapshots and
disconnected Spotify eras into model-ready features:

```bash
python -m features.daily_aggregates   # collapse each day's ~50 rows/source into 1 summary row/day
python -m features.spotify_merge      # combine historical + live top50 into one continuous series
python -m features.trends_reconcile   # historical Trends -> monthly z-scored indices (2004+)
python -m features.news_reconcile     # join GDELT historical + live VADER news signals by date
python -m features.build_feature_matrix   # final: daily wide matrix, forward-filled, with derived (lag/delta/rolling/spike) features
```

Build the regime labels (ground truth). This is the **label** side of the
project and never touches the feature matrix — see `labels/__init__.py`:

```bash
python -m sources.market_source        # pull raw prices first (manual, not part of build_dataset.py)
python -m labels.build_regime_labels   # runs both axes internally -> data/regime_labels_weekly.csv
```

Train and run the regime-detection model:

```bash
python -m model.regime_train     # KMeans regime discovery (weekly mood signals only) + XGBoost classifier, saves to model/artifacts/
python -m model.regime_predict   # classifies the most recent week into a regime; --week-ending YYYY-MM-DD for any past week
```

## Output

All output lands in `data/`, one file per source:

```
data/top50_YYYY-MM-DD.csv               daily Spotify chart snapshot
data/trends_top_YYYY-MM-DD.csv          daily top Google search terms
data/news_top_YYYY-MM-DD.csv            daily top news headlines
data/finance_news_top_YYYY-MM-DD.csv    daily top financial news
data/youtube_top_YYYY-MM-DD.csv         daily top YouTube videos
data/sentiment_proxies_weekly.csv       ongoing weekly time series (rewritten each run, not dated)
data/trends_historical_raw.csv          Google Trends backfill to 2004, raw (not z-scored), rewritten each run
data/news_historical_daily.csv          GDELT daily news tone/volume, best-effort back to 2015, rewritten each run
data/top50_historical_ingested.csv      third-party historical Spotify Top 50 (2023-2024), ingested into this project's schema
data/top50_kaggle_ingested.csv          Kaggle Spotify charts (2017-01..2026-05), US top-50, ingested into this project's schema
data/track_features_cache.csv           per-song NLP audio-feature cache, keyed by track_id/artist::title — reused across runs and datasets
data/top50_full_history.csv             historical + live Spotify Top 50 combined into one continuous series (from features/spotify_merge.py)
data/features/<source>_daily.csv        per-source daily summaries (from features/daily_aggregates.py) — one row per day, not per item
data/trends_reconciled_monthly.csv      historical Trends z-scored indices/composites, monthly, 2004+ (from features/trends_reconcile.py)
data/news_reconciled_daily.csv          GDELT historical + live VADER news signals joined by date, kept as separate columns (from features/news_reconcile.py)
data/market_prices_daily.csv            raw daily total-return closes for all 18 label-side tickers (gitignored — re-pullable)
data/labels_confidence_weekly.csv       weekly risk-ladder spread (confidence axis)
data/labels_control_weekly.csv          weekly vol-normalized sector dispersion (control axis)
data/regime_labels_weekly.csv           FINAL GROUND TRUTH — one regime label per week (from labels/build_regime_labels.py)
data/feature_matrix.csv                 final model-ready matrix: one row/calendar day, Spotify daily aggregate + all mood signals forward-filled (capped, with *_stale_days columns) + derived lag/delta/rolling/spike-flag features (from features/build_feature_matrix.py)
model/artifacts/                        trained regime model — scaler.joblib, kmeans.joblib, classifier.json, regime_profiles.csv (each regime's mean signal values, for naming them), feature_columns.json (from model/regime_train.py)
```

## Project structure

```
build_dataset.py            orchestrator — runs every source, no cross-source joining
sources/
  spotify_source.py         Spotify Top 50 (US + World) + audio features
  chart_source.py           kworb.net chart scraper, used by spotify_source.py
  feature_estimation.py     NLP-based audio-feature estimation (lyrics/genre), used by spotify_source.py
  trends_source.py          Google Trends top searches (public RSS feed)
  news_source.py            APITube top headlines
  finance_news_source.py    marketaux top financial news
  youtube_source.py         YouTube most-popular chart
  sentiment_proxies_source.py   7 behavioral/economic mood indices + composites
  trends_backfill.py        historical Google Trends backfill to 2004 (raw, expanding-window), reuses baskets from sentiment_proxies_source.py
  trends_stitch_backfill.py extends the WEEKLY mood proxies past Google's 5-year granularity wall by rescaling overlapping windows onto a common scale
  news_backfill.py          historical GDELT daily news tone/volume via the DOC API (legacy — see caveats)
  gdelt_bq_backfill.py      historical GDELT daily tone via the gdelt-bq BigQuery public dataset — no rate limits, uniform 2015+ coverage
  spotify_backfill.py       ingests a third-party historical Spotify Top-50 CSV into this project's schema (resumable, checkpointed)
  kaggle_charts_ingest.py   ingests a Kaggle Spotify-charts CSV (2017-2026) into this project's schema, US top-50 only
  track_feature_cache.py    persistent per-song audio-feature cache — estimate a track once, reuse it across every dataset and run
  sentiment.py               shared VADER sentiment scorer
  market_source.py           LABEL-side daily prices (risk ladder, 11 SPDR sectors, ^SKEW) via yfinance
labels/                      REGIME GROUND TRUTH — realized asset prices ONLY, never joined into the feature matrix
  weekly_prices.py           shared daily->weekly conversion + week convention (used by both axes so they can't drift)
  confidence_axis.py         risk-ladder spread (GLD/IEF/HYG/USMV/SPHB/BTC-USD, fixed ordinal weights)
  control_axis.py            volatility-normalized cross-sectional dispersion across the 11 SPDR sectors
  build_regime_labels.py     applies THE forward shift + ex-post thresholds -> the final regime label
features/
  daily_aggregates.py        collapses each per-item daily source into one row/day (mean sentiment, counts, engagement sums)
  spotify_merge.py           combines top50_historical_ingested.csv + live top50_YYYY-MM-DD.csv into one continuous series
  trends_reconcile.py        historical Trends raw data -> monthly z-scored indices/composites, reusing sentiment_proxies_source.py's formulas
  news_reconcile.py          joins GDELT historical + live VADER news signals by date (kept as separate columns, not blended)
  build_feature_matrix.py    final step — aggregates Spotify to 1 row/day, forward-fills every mood signal to daily (capped, never interpolated), adds lag/delta/rolling/spike-flag features, assembles the model-ready matrix
model/
  regime_features.py         shared weekly mood-signal feature selection/loading (used by both training and inference, so they can't silently drift onto different columns)
  regime_train.py            KMeans regime discovery (mood signals only, chart-independent) + an XGBoost classifier trained to reproduce those labels fast on new data
  regime_predict.py          scores the current (or any past) week into a trained regime using the saved classifier
  artifacts/                 saved model files (not committed — see .gitignore)
data/                        all CSV output (tracked in git — see .github/workflows/daily-collection.yml)
.github/workflows/
  daily-collection.yml       runs build_dataset.py daily via GitHub Actions, commits new data/ files back to the repo
```

## Known caveats

Each module's docstring documents its own caveats in detail (unofficial/scraped data sources, free-tier rate limits, provider quirks discovered during testing) — worth reading before trusting a number blindly. A few worth knowing up front:

- Spotify's own audio-features API is deprecated for new apps (403s expected) — `feature_estimation.py` falls back to lyrics/genre-based NLP estimates, which are *estimates*, not measurements.
- The Spotify Top 50 chart itself is sourced from kworb.net (an unofficial mirror), since Spotify no longer exposes its editorial playlists to third-party apps.
- `sentiment_proxies_source.py` uses a rolling 5-year window rather than a fixed 2020 start, because Google Trends silently degrades to monthly granularity beyond ~5 years. `sources/trends_stitch_backfill.py` gets around that wall: it fetches overlapping <=5-year windows (each weekly) and rescales the older onto the newer using their overlap, taking the weekly series from 262 to **676 weeks (2013-09 -> present)**. Rescaling is mandatory, not cosmetic — Trends normalizes 0-100 *within each request*, so concatenating two windows raw would manufacture a step change at the join that looks like a real mood shift. The scale factor is the *median* ratio over the overlap (the mean is wrecked by near-zero denominators), and the module refuses to extend a keyword at all when the overlap is too thin to estimate one — 43 low-volume keywords were declined on that basis. Run with `--report` first: it prints the scale factor and overlap width per keyword, and 5 finance keywords land near 0.18 (plausibly real, driven by a large 2021-22 spike compressing the newer window, but it makes their pre-2021 resolution coarse).
- **The feature matrix used to start at Spotify's first snapshot**, because `build_feature_matrix.py` built its calendar from `spotify_daily.index.min()`. That single line made a source which is not this project's thesis — and which covers 77 of 1,185 weeks, with a permanent ~20-month hole — define the start of all history, discarding years of mood-proxy and news coverage already on disk. The matrix now spans every source. Usable modelling weeks (features complete *and* a label present) went from 170 to **597**, and `complacent_herding` from 13 weeks to 83, which is what makes the 5-class problem trainable. Note the matrix now *spans* to 2003-12, but weeks before 2013-09 come from the MONTHLY historical Trends file forward-filled to daily — coarser, and on a different z-score window. They fall outside the labelled window anyway, but filter to 2013-09+ if you ever model on mood proxies alone.
- Free-tier API plans (APITube, marketaux) have real rate/quota limits that can zero out a day's data — each module logs *why* a row is missing rather than failing silently.
- `trends_backfill.py` returns RAW (not z-scored) interest values across multiple overlapping expanding windows, on purpose — see its docstring for why (normalization-leakage avoidance) and for what's deliberately left to a later feature-engineering step (window selection per as-of date, z-scoring, resampling to a common cadence).
- **The GDELT DOC API is effectively unusable for backfilling, and `sources/gdelt_bq_backfill.py` is the way around it.** Measured 2026-08-12: one year-chunk burned ~10 minutes over 4 retries and returned nothing, and an 8-minute run of the weekly VADER backfill completed zero weeks. The 429 body says *"Please limit requests to one every 5 seconds"* while this project already spaces at 30s, so it is not fixable by being politer; adding a browser User-Agent (worth testing, since that fixed Cboe's CDN) changes nothing either. GDELT's own advice for high-volume use is to query the bulk datasets instead. The BigQuery module does that: one SQL query replaces thousands of throttled requests, covers 2015-02 to present uniformly, and needs only a free BigQuery sandbox project (no credit card). It writes `avg_tone_bq`/`volume_bq` — deliberately separate names, because GKG has no source-country column so it aggregates all monitored articles rather than the DOC API's `sourcecountry:US` slice. Note it does **not** replace `news_vader_backfill.py`: GKG has no article titles, so VADER-on-titles cannot be reproduced from BigQuery.
- BigQuery is a metered resource, so that module estimates before it spends: `--dry-run` reports bytes scanned without consuming quota, queries are chunked by year and estimated individually, and `--max-gb` (default 200) aborts a run that would scan more than expected. The free tier is 1TB/month. Cost control comes from the `_PARTITIONTIME` filter and selecting only the needed columns — without both, a single query can scan the entire multi-TB table.
- `news_backfill.py`'s historical range relies on undocumented GDELT DOC API behavior (officially only ~3 months is guaranteed) and hit a severe, longer-than-documented rate limit in testing (429s persisting 10+ minutes regardless of request spacing) — see its docstring. A run that comes back mostly/entirely empty likely means the rate limit is still active, not a bug; re-run later. A fully reliable path to deep GDELT history exists via the `gdelt-bq` BigQuery public dataset, not implemented here (requires a GCP project).
- `spotify_backfill.py`: a single Genius/Last.fm/Spotify network call can hang indefinitely in a way the underlying library's own `timeout=` doesn't catch (confirmed live — an established TCP connection that just never receives a response). Each track's estimation runs with a hard wall-clock deadline (`PER_TRACK_TIMEOUT_SECONDS`) in a daemon thread specifically because `concurrent.futures.ThreadPoolExecutor` doesn't work for this — its worker threads are non-daemon and get joined at interpreter exit, so a stuck call still blocks the script from ever finishing even after you've "given up" on it. See the module's docstring.
- **The ~20-month Spotify gap (Nov 2024 - Jul 2026) is now essentially closed.** `sources/kaggle_charts_ingest.py` ingests `gonzalopezgil/spotify-charts-daily-updated` (daily top-200 per country, 2017-01..2026-05, still updated), filtered to US top-50: 171,749 rows across 3,435 days, covering 548 of the 609 gap days. Spotify chart coverage in the feature matrix went from 77 to 495 weeks. One gap over three weeks remains — 56 days ending 2026-07-26, between where that dataset stops and live collection starts; Wayback Machine snapshots of kworb (the same page `chart_source.py` scrapes, ~93% weekly coverage over that period) are the natural fix if it matters. Note `dhruvildave/spotify-charts` was evaluated first and is strictly superseded — same 2017 start, stops in 2021, and lacks days_on_chart/peak_rank/release_date. Both are truncated to top-50 deliberately: a top-200 mean is a different instrument from a top-50 mean, and mixing them would put a step change in every chart feature at the join.
- **Audio features are cached per song, not recomputed per row** (`sources/track_feature_cache.py`). Chart data is 32.7x redundant — 173,450 rows across only 5,298 unique (track, artist) pairs — and songs recur for years, so the same tracks reappear constantly. `feature_estimation.py`'s `EstimationCache` is in-memory and per-run, and `spotify_backfill.py` dedupes only within one file; nothing carried a measured song into a later ingest, so every new dataset re-paid the full cost. Seeding the cache from already-measured rows and applying it took ~4 seconds, made zero API calls, and filled 258,023 cells — taking `energy_mean`/`valence_mean` from **77 to 460 weeks**, and usable weeks with the full feature set from 76 to 456. Outcomes are cached rather than raw lyrics/tags (so a hit costs no network call at all), negative results are recorded so hopeless tracks are not retried forever, and filling never overwrites an existing value. **4,457 tracks remain unestimated** — roughly 1-2 hours via `--estimate`, resumable in slices.
- Google's Genius.com blocks lyrics requests from cloud/CI IP ranges (Cloudflare bot-protection) — confirmed on GitHub Actions runners. `feature_estimation.py` falls back to a genre-based prior for valence in that case rather than leaving it null; see `spotify_source.py`'s and `feature_estimation.py`'s docstrings.
- `spotify_backfill.py`'s Spotify search step hit real, severe rate limiting live (a `Retry-After` of over 15 hours at one point) — fixed to cap how long it will ever sleep for, and to give search its own timeout budget separate from the (slower, flakier) lyrics/genre lookups. `track_id`/`album_name` ended up populated for 71% of the 977 historical tracks after two retry passes; the rest are blank (these were always documented as best-effort bonus columns, not core data). Also fixed: token-freshness tracking now uses wall-clock `time.time()`, not `time.monotonic()` — confirmed live, twice, that monotonic time did not reliably track real elapsed time on this machine across long-running background jobs.
- Google Trends degrades further than previously known: beyond ~5 years it's monthly (already documented), but confirmed live that a ~22-year window comes back at roughly YEARLY granularity (23 points for 2004-2026). `features/trends_reconcile.py`'s 2024-2026 output rows are consequently sparse — inconsequential in practice, since that period is already covered at full weekly quality by the live `sentiment_proxies_weekly.csv`.
- **`sentiment_proxies_weekly.csv` used to be destroyed by its own failure mode — fixed 2026-08-12.** Every run re-fetches all 15 Google Trends baskets and the file was rewritten in full, so any basket that failed simply vanished from the file, and a run where *everything* failed replaced 262 weeks of history with an empty frame. Git history over 11 consecutive daily runs (2026-08-02..08-12) shows the column count swinging 20, 1, 15, 8, 6, 21, 23, 15, 23, 1 — three runs wiped the file entirely, and `features/build_feature_matrix.py` then died with `KeyError: 'week_ending'`. This also explains the earlier observation that `speculation_index`/`fear_greed_ratio`/`asset_spectrum_zscore` were "100% null, then self-healed": that was the same instability, seen from the lucky side. `save_to_csv()` now merges with what's on disk (union of weeks and columns; a fresh real value always wins, a stored value is never replaced by NaN) and refuses to write a run that produced nothing — so a later good run still repairs earlier gaps, but no run can erase history. **This fix only protects the daily GitHub Action once it is pushed.**
- **The feature/label boundary is the project's core invariant.** Nothing under `labels/` or `sources/market_source.py` may be joined into `data/feature_matrix.csv` or added to `model/regime_features.py`'s column lists. The whole claim being tested is that *alternative* data predicts *price* regimes; a single price-derived feature column would make the model partly predict price from price. This is a directory boundary rather than a convention because it blurred once already during design.
- **Cboe's equity put/call ratio is not obtainable for free past 2019**, which changed the control axis's design. Confirmed live 2026-08-11: Yahoo's `PCCE` ticker is the *Polen Capital China Growth ETF* — it returns real, plausible-looking daily data that would have silently contaminated the label; `^PCCE`/`^CPCE`/`^PCALL`/`^PCEALL`/`^PCEQ` all return nothing; Cboe's own free CSVs stop at 2019-10-04; and `^COR3M`/`^COR1M` return no data on Yahoo at all (despite secondary sources saying otherwise), while `^DSPX` only starts 2024-05-22 there.
- **`^SKEW` was designed into the control axis, then removed on evidence.** The axis originally paired sector dispersion with `^SKEW` and only assigned a directional regime when both agreed. Measured 2026-08-12, that premise is false: they agree on only 46-51% of weeks (at or below chance) and correlate -0.09 to -0.19. The agreement gate would have been filtering on a coin flip while cutting usable weeks per regime from ~27 to ~13. `^SKEW` is still collected and written to `labels_control_weekly.csv` as a diagnostic, but contributes nothing to the score.
- **The confidence axis scales each ladder rung by a fixed divisor, and this is load-bearing.** A rung's influence on the weighted sum is `weight x that rung's volatility`; unscaled, effective influence would run roughly BTC 22 / GLD 5 / SPHB 4.5 / IEF 1.2, and `confidence_score` would collapse into "did bitcoin go up." The divisors are long-run weekly return standard deviations measured once and hard-coded — deliberately *not* re-estimated on a rolling window, so gold isn't quietly down-weighted during exactly the flight-to-safety events the label needs to catch.
- **Control-axis z-scoring is rolling (5y), not expanding — expanding was tried and is unusable.** These series carry a strong secular trend (mean `^SKEW` rose ~119 in 2007 to ~149 in 2024), so an expanding z-score largely encodes *how late in history a week falls*: the expanding `z_skew_inverted` came out negative in 21 of 22 years. A rolling window compares each week to its own era, which is also the better semantics for a regime.
- **Regime thresholds are ex-post (full-sample quantiles) on purpose** — the one deliberate exception to this project's no-lookahead discipline, and confined to `labels/build_regime_labels.py`. Regimes are a descriptive taxonomy defined over the study period; the model is trained once on history and then applied forward. No *feature* ever sees future data, and the control axis's z-scoring stays strictly point-in-time. Stated plainly so it can be checked: a boundary at the 40th percentile of full history could not have been known in real time.
- **`complacent_herding` is thin where it matters** — 13 weeks (7.6%) in the 2023-05+ window where alternative-data features actually exist, versus 14.2% across full history. It is also the hardest quadrant to separate, since it and `confident_differentiated` are both positive-confidence and differ only on the control axis. Decide deliberately between class weighting, merging it into baseline, or collapsing to 3 classes before reading anything into its recall.
- **Regime model's cluster separation is modest, not sharp**: `model/regime_train.py`'s KMeans silhouette scores across K=3..6 all land in the 0.17-0.19 range (0=overlapping clusters, 1=perfectly separated) — with ~168 weeks of history and mood-only features, the discovered regimes are real but not crisply distinct. The XGBoost classifier's near-perfect holdout accuracy reflects how well it reproduces KMeans's own labels, not how well-separated the underlying regimes are — read `model/artifacts/regime_profiles.csv` before trusting a specific regime's meaning, and expect this to sharpen as more weeks of history accumulate.
- **Reddit was removed from the project (2026-08-12).** `social_source.py` ran for 13 consecutive days and produced 13 header-only files — 0 rows, every day — so it contributed nothing but a permanently-null column. The source module, its data, and its wiring are gone. Note that `social_engagement_index`/`social_withdrawal_ratio` in `sentiment_proxies_source.py` are NOT Reddit despite the shared name prefix — they are Google Trends dating-isolation baskets and were deliberately kept. (They briefly appeared to be 100% null; that was the overwrite bug below, not a basket failure — they are 98.9% populated in a healthy file.)
- Several live daily-collection sources (`finance_news`, `trends` per-item, `youtube`, `vader`-scored news) only have a handful of days of history so far since scheduled collection just started — their columns in `feature_matrix.csv` are correspondingly >99% NaN today and will fill in as the daily pipeline keeps running.

## Roadmap

Feature-engineering step (turning raw collection into a model-ready matrix):
- [x] Step 1: collapse per-item daily snapshots into one summary row/day (`features/daily_aggregates.py`)
- [x] Step 2: reconcile `trends_historical_raw.csv` into monthly z-scored indices/composites, 2004+ (`features/trends_reconcile.py`) — window-selection picks the tightest-fitting expanding window per date; reuses `sentiment_proxies_source.py`'s index/composite formulas directly rather than duplicating them
- [x] Step 3: join GDELT historical + live VADER news signals by date (`features/news_reconcile.py`) — kept as separate columns, not blended (different instruments: broad-monitoring tone score vs. top-50-headline lexicon score)
- [x] Step 4: merge historical + live Spotify eras into one series (`features/spotify_merge.py`)
- [x] Step 5: derived features (lags, deltas, rolling means, spike flags), cadence alignment, and final wide-matrix assembly (`features/build_feature_matrix.py`) — aggregates Spotify to one row/day (the target side), forward-fills every mood signal to daily with a per-source staleness cap (never interpolated — see the module's docstring for why), and adds lag/delta/rolling-mean/spike-flag features for a curated set of key columns

`misery_index`/FRED macroeconomic data was considered for the original feature set and explicitly excluded from scope.

Label construction (the supervised ground truth):
- [x] Step 1: pull raw label-side prices (`sources/market_source.py`) — 18 tickers, total return, all verified present with 172 weeks of coverage over the alternative-data window
- [x] Step 2: build the two axes and the final label (`labels/`) — validated: the forward shift is exactly 7 days on every row, the COVID crash weeks label `panic_crisis`, regime means line up with their definitions, and vol-normalization leaves the axes genuinely orthogonal (corr = +0.017)
- [ ] Step 3: decide the class structure before modeling — see the `complacent_herding` caveat above

Modeling:
- [ ] **Migrate `model/` to the supervised design.** It currently implements the earlier unsupervised approach (KMeans over mood signals, XGBoost trained to reproduce its own cluster labels) and does not yet use `data/regime_labels_weekly.csv` at all. The rewrite drops KMeans/silhouette entirely and trains directly against the realized-price labels; `model/regime_features.py`'s exclusion of the Spotify chart columns should also be revisited, since the circularity that motivated it no longer exists — with an asset-price label, `energy_mean`/`valence_mean`/`chart_turnover` become legitimate features, and the project's original thesis finally gets tested as a prediction rather than a correlation.
- [x] Regime detection v1 (SUPERSEDED — see above): KMeans clusters weekly mood signals (chart-independent) into K regimes; an XGBoost classifier is trained to reproduce those labels for fast inference on new weeks (`model/regime_train.py`, `model/regime_predict.py`). See Known Caveats — cluster separation is modest at current history length, and the discovered regimes still need human-assigned names/meanings via `model/artifacts/regime_profiles.csv`.
- [ ] Name/interpret the discovered regimes and correlate them against the Spotify chart-mood aggregate (`energy_mean`/`valence_mean`/`chart_turnover` in `feature_matrix.csv`) — the actual "does consumer confidence line up with what people stream" question this project set out to test, not yet done.

Also:
- Correlation analysis joining everything above once enough history has accumulated
