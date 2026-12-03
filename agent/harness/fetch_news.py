"""
Fetch and freeze the market news both arms read: agent/datasets/news/{ASSET}.parquet.

Both arms read this one file, so news never differs between them. It comes from
Alpaca's news API (Benzinga's feed), which needs a free paper-trading key in the
repository-root .env: ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY.

THE SELECTION RULE, PRE-REGISTERED 2026-11-04 (agent/PREREGISTRATION.md):
  1. Only articles tagged with the asset that have article text. About three in
     four SPY items are one-line newsdesk headlines with no body.
  2. title = the headline, text = the first TEXT_CHARS characters of the body.
     The API's summaries are about one sentence, too thin to summarise.
  3. An article belongs to the first weekly bar whose close is at or after its
     original publication time, so anything after the close waits a week. The
     agent decides after that close (harness/build_weekly.py). Half days close
     at 13:00, not 16:00 (EARLY_CLOSES).
  4. An article edited after its bar's close is dropped: its text may not be
     what could be read at the time.
  5. Repeated headlines within a bar are dropped, keeping the earliest. Then at
     most CAP per bar, evenly spaced by publication time, which covers the whole
     week and involves no judgement about which stories matter. FinAgent draws a
     random 20 when a step has more (latest_market_intelligence_summary.py), so
     arms and repeats could read different news; capping here stops that firing.

THE FILE IS FROZEN like the feature matrix. A later fetch can differ, because
articles get edited, so this script keeps the raw download
(datasets/news/raw_alpaca_{ASSET}.jsonl), rebuilds from it, and refuses a result
that does not match FROZEN_NEWS_SHA256. Stage 0 checks the weekly copy the runs
read. The hash covers the rows rather than the file, so a different pyarrow
version cannot trip it.

Alpaca says its data may not be redistributed, so article text stays out of git.
datasets/ is gitignored, and only article ids and counts are committed, under
results/news/. The same goes for anything else holding prompts: run receipts,
memories and logs.

Run from agent/ after build_weekly.py has made the weekly prices:
    .venv/bin/python harness/fetch_news.py          # downloads once, then reuses the download
    .venv/bin/python harness/build_weekly.py        # stamps the news onto the weekly bars
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import os
import re
import statistics
import time
import warnings
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning, XMLParsedAsHTMLWarning

from build_guidance import DEFAULT_CONFIG, config_literals

AGENT = Path(__file__).resolve().parents[1]
DATASETS = AGENT / "datasets"
API = "https://data.alpaca.markets/v1beta1/news"
CAP, TEXT_CHARS = 20, 2000
COLUMNS = ["timestamp", "type", "source", "title", "text"]
REPORT_DIR = AGENT / "results" / "news" / "2026-11-04_alpaca_spy"
log = logging.getLogger("fetch_news")
# Some article bodies are only a link or an XML fragment. They parse as text.
warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Bars whose last trading day was a half day: the market closed at 13:00 ET.
EARLY_CLOSES = {"2023-11-24", "2024-11-29", "2025-07-03", "2025-11-28"}

# The study's frozen news, from harness/fetch_news.py's rule and download. To
# change it deliberately, update this line and say why in the pre-registration.
FROZEN_NEWS_SHA256 = "ce8bcd0b0c1cd54bd2877be07f4c91276e5a506392d50480e84354657f3d70b4"


def news_sha256(frame: pd.DataFrame) -> str:
    """A hash of the rows, in file order."""
    digest = hashlib.sha256()
    for row in frame[COLUMNS].itertuples(index=False):
        fields = (pd.Timestamp(row.timestamp).strftime("%Y-%m-%d"), row.type, row.source, row.title, row.text)
        digest.update(("\x1f".join(fields) + "\x1e").encode())
    return digest.hexdigest()


def clean(markup: str | None) -> str:
    """Plain text from the API's HTML, on one line."""
    soup = BeautifulSoup(markup or "", "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return re.sub(r"\s+", " ", html.unescape(soup.get_text(" "))).strip()


def bar_closes(bar_dates) -> pd.DatetimeIndex:
    """The moment each bar closes, in UTC."""
    hours = [13 if d.strftime("%Y-%m-%d") in EARLY_CLOSES else 16 for d in bar_dates]
    closes = [d.tz_localize("America/New_York") + pd.Timedelta(hours=h) for d, h in zip(bar_dates, hours)]
    return pd.DatetimeIndex(closes).tz_convert("UTC")


def select(raw: pd.DataFrame, bar_dates, start: str, end: str) -> tuple[pd.DataFrame, dict]:
    """Apply the rule. `bar_dates` are all weekly bars; start and end bound those kept."""
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(bar_dates)))
    closes = bar_closes(dates)
    d = raw.copy()
    counts = {"downloaded": len(d)}

    d["title"], d["text"] = d["headline"].map(clean), d["content"].map(clean)
    d = d[(d["title"] != "") & (d["text"] != "")]
    counts["with_text"] = len(d)

    d["published"] = pd.to_datetime(d["created_at"], utc=True, format="ISO8601")
    d["edited"] = pd.to_datetime(d["updated_at"], utc=True, format="ISO8601")
    position = closes.searchsorted(d["published"], side="left")
    d = d[position < len(closes)].assign(_bar=position[position < len(closes)])
    d["timestamp"] = dates[d["_bar"].to_numpy()]
    d = d[(d["timestamp"] >= pd.Timestamp(start)) & (d["timestamp"] <= pd.Timestamp(end))]
    counts["in_window"] = len(d)

    d = d[d["edited"] <= closes[d["_bar"].to_numpy()]]
    counts["not_edited_after_close"] = len(d)

    d = d.sort_values(["published", "id"])
    d = d[~d.assign(_key=d["title"].str.casefold()).duplicated(["timestamp", "_key"])]
    counts["unique_headlines"] = len(d)

    chosen = []
    for _, week in d.groupby("timestamp"):
        n = len(week)
        chosen.append(week.iloc[[i * n // CAP for i in range(CAP)]] if n > CAP else week)
    out = pd.concat(chosen)
    counts["selected"] = len(out)
    out = out.assign(type="news", text=out["text"].str[:TEXT_CHARS])
    return out.reset_index(drop=True), counts


def download(asset: str, start: str, end: str, path: Path) -> None:
    """Every article tagged with the asset, text included. Limits: 50 a page, 200 calls a minute."""
    import requests
    from dotenv import load_dotenv

    load_dotenv(AGENT.parent / ".env")
    headers = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY_ID"].strip(),
               "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET_KEY"].strip()}
    params = {"symbols": asset, "start": start, "end": end, "limit": 50, "sort": "asc",
              "include_content": "true"}
    partial = path.with_suffix(".partial")
    partial.parent.mkdir(parents=True, exist_ok=True)
    total, token = 0, None
    with partial.open("w") as out:
        while True:
            response = requests.get(API, headers=headers, timeout=120,
                                    params=params | ({"page_token": token} if token else {}))
            if response.status_code == 429:
                time.sleep(20)
                continue
            response.raise_for_status()
            page = response.json()
            for article in page["news"]:
                out.write(json.dumps({k: article.get(k) for k in (
                    "id", "created_at", "updated_at", "headline", "content", "symbols", "source", "url")}) + "\n")
            total += len(page["news"])
            token = page.get("next_page_token")
            if not token:
                break
            time.sleep(0.35)
    partial.rename(path)
    log.info("downloaded %d articles to %s", total, path)


def report(selected: pd.DataFrame, counts: dict, bar_dates, cfg: dict, frozen: str) -> None:
    """Article ids and counts for the repository. No headlines or text."""
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(bar_dates)))
    weekly = selected.groupby("timestamp").size()
    windows = {"train": (cfg["train_start_date"], cfg["train_end_date"]),
               "evaluation": (cfg["valid_start_date"], cfg["valid_end_date"])}
    summary = {"rule": "harness/fetch_news.py", "source": "Alpaca news API (Benzinga)", "asset": cfg["selected_asset"],
               "cap_per_bar": CAP, "text_chars": TEXT_CHARS, "sha256": frozen, "counts": counts,
               "text_length_median": statistics.median(selected["text"].str.len()),
               "cut_at_text_chars": int((selected["text"].str.len() == TEXT_CHARS).sum())}
    for name, (start, end) in windows.items():
        bars = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
        n = weekly.reindex(bars, fill_value=0)
        summary[name] = {"bars": len(bars), "articles": int(n.sum()), "fewest_on_a_bar": int(n.min()),
                         "median": float(n.median()), "bars_below_cap": int((n < CAP).sum()),
                         "bars_below_5": int((n < 5).sum()), "bars_empty": int((n == 0).sum())}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    selected.assign(bar=selected["timestamp"].dt.strftime("%Y-%m-%d"), published=selected["created_at"],
                    chars=selected["text"].str.len())[["bar", "id", "published", "chars"]].to_csv(
        REPORT_DIR / "selected_articles.csv", index=False)
    print(json.dumps(summary, indent=2))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-6s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--new-snapshot", action="store_true",
                    help="write a result that differs from FROZEN_NEWS_SHA256, to adopt it on purpose")
    args = ap.parse_args()
    cfg = config_literals(args.config)
    asset = cfg["selected_asset"]

    bars = pd.read_parquet(DATASETS / "weekly" / "price" / f"{asset}.parquet")["timestamp"]
    raw_path = DATASETS / "news" / f"raw_alpaca_{asset}.jsonl"
    first_week = pd.Timestamp(cfg["train_start_date"]) - pd.Timedelta(days=7)
    if not raw_path.exists():
        end = pd.Timestamp(cfg["valid_end_date"]) + pd.Timedelta(days=1)
        download(asset, first_week.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"), raw_path)

    selected, counts = select(pd.read_json(raw_path, lines=True, dtype={"id": str}, convert_dates=False),
                              bars, cfg["train_start_date"], cfg["valid_end_date"])
    digest = news_sha256(selected)
    if FROZEN_NEWS_SHA256 and digest != FROZEN_NEWS_SHA256 and not args.new_snapshot:
        raise SystemExit(f"This selection (sha256 {digest[:12]}...) is not the frozen news "
                         f"({FROZEN_NEWS_SHA256[:12]}...). Nothing written. Restore the download, or "
                         "adopt it on purpose with --new-snapshot and update FROZEN_NEWS_SHA256.")
    out = DATASETS / "news" / f"{asset}.parquet"
    selected[COLUMNS].to_parquet(out, index=False)
    log.info("wrote %s: %d articles, sha256 %s", out, len(selected), digest)
    report(selected, counts, bars, cfg, digest)


if __name__ == "__main__":
    main()
