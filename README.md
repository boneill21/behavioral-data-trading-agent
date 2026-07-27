# consumer-regime-detection

Daily/weekly data pipeline that pulls Spotify chart activity alongside independent public-mood signals — news, search trends, financial-news sentiment, and a set of behavioral/economic "regime" proxies — to explore whether shifts in consumer sentiment or economic mood line up with shifts in what people are streaming.

## Why

Music consumption is often treated as a lagging cultural indicator, but it may also carry a real-time signal about collective mood. This project doesn't assume that link exists — it builds independent, comparable daily/weekly snapshots of both sides (what's popular in music, and what the broader "regime" of public/economic mood looks like) so that correlation can actually be tested later, rather than assumed.

## What it collects

Each data source is independent and answers a different question. Nothing is joined at collection time — sources are combined later, by date, once there's enough history to analyze.

| Source | Question it answers | Cadence |
|---|---|---|
| `sources/spotify_source.py` | What songs are popular (US + World Top 50), with audio features (energy, loudness, tempo, valence, danceability) | Daily snapshot |
| `sources/trends_source.py` | What's trending in Google search, generally | Daily snapshot |
| `sources/news_source.py` | What's in the news, generally (APITube top headlines) | Daily snapshot |
| `sources/finance_news_source.py` | What's moving financial markets (marketaux) | Daily snapshot |
| `sources/sentiment_proxies_source.py` | 7 behavioral/economic mood indices (Fear-Greed spectrum, fat/sugar cravings, escapism, dating-app isolation, divorce/birth-rate confidence, wedding confidence, fitness spending) derived from fixed Google Trends keyword baskets, plus 5 cross-feature composites | Weekly time series (~5 years back) |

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
python -m sources.sentiment_proxies_source
python -m sources.spotify_source
```

(Standalone modules must be run with `-m` from the repo root — they use package-relative imports, so `python sources/trends_source.py` will fail.)

## Output

All output lands in `data/`, one file per source:

```
data/top50_YYYY-MM-DD.csv               daily Spotify chart snapshot
data/trends_top_YYYY-MM-DD.csv          daily top Google search terms
data/news_top_YYYY-MM-DD.csv            daily top news headlines
data/finance_news_top_YYYY-MM-DD.csv    daily top financial news
data/sentiment_proxies_weekly.csv       ongoing weekly time series (rewritten each run, not dated)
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
  sentiment_proxies_source.py   7 behavioral/economic mood indices + composites
  sentiment.py               shared VADER sentiment scorer
data/                        all CSV output (gitignored)
```

## Known caveats

Each module's docstring documents its own caveats in detail (unofficial/scraped data sources, free-tier rate limits, provider quirks discovered during testing) — worth reading before trusting a number blindly. A few worth knowing up front:

- Spotify's own audio-features API is deprecated for new apps (403s expected) — `feature_estimation.py` falls back to lyrics/genre-based NLP estimates, which are *estimates*, not measurements.
- The Spotify Top 50 chart itself is sourced from kworb.net (an unofficial mirror), since Spotify no longer exposes its editorial playlists to third-party apps.
- `sentiment_proxies_source.py` uses a rolling 5-year window rather than a fixed 2020 start, because Google Trends silently degrades to monthly granularity beyond ~5 years.
- Free-tier API plans (APITube, marketaux) have real rate/quota limits that can zero out a day's data — each module logs *why* a row is missing rather than failing silently.

## Roadmap

- `sources/youtube_source.py` — top trending videos (YouTube Data API)
- `sources/social_source.py` — top Reddit/Twitter posts
- Correlation analysis joining the daily/weekly snapshots above once enough history has accumulated
