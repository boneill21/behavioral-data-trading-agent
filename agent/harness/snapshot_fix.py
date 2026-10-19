"""
Replacement for snapshot_selenium.snapshot.make_snapshot, installed by main.py.

FinAgent renders its Kline and trading charts to HTML with pyecharts, then
screenshots them in headless Chrome through the `snapshot-selenium` package.
That package has two defects that matter here:

1. It loads the chart page from where FinAgent wrote it. On macOS, a Chrome
   started by Selenium is not allowed to read files under ~/Desktop (privacy
   protection), so the page comes up as ERR_ACCESS_DENIED and every chart
   fails with "echarts is not defined". It also builds the URL as
   "file://" + abspath(path), without URL-encoding.
2. It starts a new Chrome for every chart and never quits it. A full run
   renders two charts a day, so thousands of orphaned Chrome processes.

FinAgent's plot wrappers catch the resulting exception, print it and return
None, and the prompt builder then substitutes "There is no figure as it is
trading initialised." So both defects degrade the run silently. main.py also
refuses a missing chart for that reason.

This version copies the page and its sibling echarts.min.js into a temporary
directory Chrome can read, loads it by a proper file URI, and reuses one Chrome
for the whole run, quitting it at exit. The image comes back to Python as a
data URL and pyecharts writes it to the original location, so nothing else
changes. pyecharts looks up `engine.make_snapshot` at call time, so replacing
the module attribute is enough; no vendored or installed file is edited.
"""

from __future__ import annotations

import atexit
import shutil
import tempfile
import time
from pathlib import Path

import snapshot_selenium.snapshot as engine

_driver = None
_stage = tempfile.TemporaryDirectory(prefix="finagent-charts-")


def _shared_driver():
    global _driver
    if _driver is None:
        _driver = engine.get_chrome_driver()
        atexit.register(_quit)
    return _driver


def _quit():
    global _driver
    if _driver is not None:
        try:
            _driver.quit()
        finally:
            _driver = None


def _stage_page(html_path: str) -> Path:
    """Copy the page, and its echarts.min.js once, somewhere Chrome may read."""
    src = Path(html_path).resolve()
    stage = Path(_stage.name)
    js = src.with_name("echarts.min.js")
    if js.exists() and not (stage / js.name).exists():
        shutil.copy2(js, stage / js.name)
    staged = stage / src.name
    shutil.copy2(src, staged)
    return staged


def _render(chrome, url: str, delay: int, snapshot_js: str):
    chrome.get(url)
    time.sleep(delay)
    return chrome.execute_script(snapshot_js)


def make_snapshot(html_path: str, file_type: str, pixel_ratio: int = 2,
                  delay: int = 2, browser: str = "Chrome", driver=None):
    if delay < 0:
        raise Exception("Time travel is not possible")
    if file_type == "svg":
        snapshot_js = engine.SNAPSHOT_SVG_JS
    else:
        snapshot_js = engine.SNAPSHOT_JS % (file_type, pixel_ratio)

    if html_path.startswith("http"):
        return _render(driver or _shared_driver(), html_path, delay, snapshot_js)

    staged = _stage_page(html_path)
    try:
        if driver is not None:
            return _render(driver, staged.as_uri(), delay, snapshot_js)
        try:
            return _render(_shared_driver(), staged.as_uri(), delay, snapshot_js)
        except Exception:
            # A crashed shared Chrome would fail every later chart; restart once.
            _quit()
            return _render(_shared_driver(), staged.as_uri(), delay, snapshot_js)
    finally:
        staged.unlink(missing_ok=True)


def install() -> None:
    engine.make_snapshot = make_snapshot
