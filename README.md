# consumer-regime-detection

Daily/weekly data pipeline that pulls Spotify chart activity alongside independent public-mood signals — news, search trends, financial-news sentiment, and a set of behavioral/economic "regime" proxies — to explore whether shifts in consumer sentiment or economic mood line up with shifts in what people are streaming.

## Why

Music consumption is often treated as a lagging cultural indicator, but it may also carry a real-time signal about collective mood. This project doesn't assume that link exists — it builds independent, comparable daily/weekly snapshots of both sides (what's popular in music, and what the broader "regime" of public/economic mood looks like) so that correlation can actually be tested later, rather than assumed.

## What it collects

Each data source is independent and answers a different question. Nothing is joined at collection time — sources are combined later, by date, once there's enough history to analyze.

| Source | Question it answers | Cadence |
|---|---|---|
| `sources/spotify_source.py` | What songs are popular (US + World Top 50), with audio features (energy/danceability/loudness/valence — each consolidated from real API + NLP estimates into one `_final` column — plus tempo where the real API is available) | Daily snapshot |
| `sources/trends_source.py` | What's trending in Google search, generally | Daily snapshot |
| `sources/news_source.py` | What's in the news, generally (APITube top headlines) | Daily snapshot |
| `sources/finance_news_source.py` | What's moving financial markets (marketaux) | Daily snapshot |
| `sources/youtube_source.py` | What's popular in video (YouTube's own most-popular chart) | Daily snapshot |
| `sources/social_source.py` | What's trending on Reddit (r/all top posts; Twitter/X excluded — no viable free API tier since 2023) | Daily snapshot |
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
REDDIT_CLIENT_ID=...           # required for social_source.py — https://www.reddit.com/prefs/apps
REDDIT_CLIENT_SECRET=...       # required for social_source.py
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
python -m sources.social_source
python -m sources.sentiment_proxies_source
python -m sources.spotify_source
```

(Standalone modules must be run with `-m` from the repo root — they use package-relative imports, so `python sources/trends_source.py` will fail.)

Run the historical backfills (one-time/occasional, not part of `build_dataset.py` — see each module's docstring):

```bash
python -m sources.trends_backfill    # Google Trends to 2004
python -m sources.news_backfill      # GDELT daily news tone/volume, best-effort to 2015
```

## Output

All output lands in `data/`, one file per source:

```
data/top50_YYYY-MM-DD.csv               daily Spotify chart snapshot
data/trends_top_YYYY-MM-DD.csv          daily top Google search terms
data/news_top_YYYY-MM-DD.csv            daily top news headlines
data/finance_news_top_YYYY-MM-DD.csv    daily top financial news
data/youtube_top_YYYY-MM-DD.csv         daily top YouTube videos
data/social_top_YYYY-MM-DD.csv          daily top Reddit posts
data/sentiment_proxies_weekly.csv       ongoing weekly time series (rewritten each run, not dated)
data/trends_historical_raw.csv          Google Trends backfill to 2004, raw (not z-scored), rewritten each run
data/news_historical_daily.csv          GDELT daily news tone/volume, best-effort back to 2015, rewritten each run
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
  social_source.py          Reddit r/all top posts (Twitter/X excluded)
  sentiment_proxies_source.py   7 behavioral/economic mood indices + composites
  trends_backfill.py        historical Google Trends backfill to 2004 (raw, expanding-window), reuses baskets from sentiment_proxies_source.py
  news_backfill.py          historical GDELT daily news tone/volume, best-effort back to 2015
  sentiment.py               shared VADER sentiment scorer
data/                        all CSV output (gitignored)
```

## Known caveats

Each module's docstring documents its own caveats in detail (unofficial/scraped data sources, free-tier rate limits, provider quirks discovered during testing) — worth reading before trusting a number blindly. A few worth knowing up front:

- Spotify's own audio-features API is deprecated for new apps (403s expected) — `feature_estimation.py` falls back to lyrics/genre-based NLP estimates, which are *estimates*, not measurements.
- The Spotify Top 50 chart itself is sourced from kworb.net (an unofficial mirror), since Spotify no longer exposes its editorial playlists to third-party apps.
- `sentiment_proxies_source.py` uses a rolling 5-year window rather than a fixed 2020 start, because Google Trends silently degrades to monthly granularity beyond ~5 years.
- Free-tier API plans (APITube, marketaux) have real rate/quota limits that can zero out a day's data — each module logs *why* a row is missing rather than failing silently.
- `trends_backfill.py` returns RAW (not z-scored) interest values across multiple overlapping expanding windows, on purpose — see its docstring for why (normalization-leakage avoidance) and for what's deliberately left to a later feature-engineering step (window selection per as-of date, z-scoring, resampling to a common cadence).
- `news_backfill.py`'s historical range relies on undocumented GDELT DOC API behavior (officially only ~3 months is guaranteed) and hit a severe, longer-than-documented rate limit in testing (429s persisting 10+ minutes regardless of request spacing) — see its docstring. A run that comes back mostly/entirely empty likely means the rate limit is still active, not a bug; re-run later. A fully reliable path to deep GDELT history exists via the `gdelt-bq` BigQuery public dataset, not implemented here (requires a GCP project).

## Roadmap

- Schedule `build_dataset.py` to run unattended (cron or a scheduled GitHub Action) so history accumulates daily without manual runs
- Feature-engineering step: turn `trends_historical_raw.csv` + `news_historical_daily.csv` + the daily/weekly snapshots into a leakage-free, walk-forward-ready feature matrix (window selection per as-of date, one-sided rolling z-scores, consistent cadence)
- Correlation analysis joining the daily/weekly snapshots above once enough history has accumulated
