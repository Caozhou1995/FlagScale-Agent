"""Measured surface/route behaviours of the web-search and 403 paths.

Every assertion here is pinned to a measurement made 2026-12-01 in the
container this tool runs in, not to a preference:

* The plain HTML Bing form without a market pin answered an English technical
  query with Chinese dictionary entries for the word "golden" (baike/iciba/
  eudic), while the SAME query with `mkt=en-US&setlang=en` returned the
  vendor's real product pages. A result list in the wrong language is not a
  reading about the fact.
* A vendor's rendered page answers 403 while the IDENTICAL path on its sibling
  country domain answers 200 (robots.txt measured on both hosts; the manual
  PDF lives at byte-identical URLs on both).
"""

import sys
import types

import pytest

from flagscale_agent.react.tools import web_fetch as wf


def test_html_surfaces_pin_english_market():
    surfaces = wf._search_surfaces("golden gate assembly manual")
    assert any("mkt=en-US" in u for u in surfaces), surfaces
    # the market-pinned surface must be tried BEFORE the unpinned one
    pinned = [i for i, u in enumerate(surfaces) if "mkt=en-US" in u][0]
    plain = [i for i, u in enumerate(surfaces) if u.endswith("search?q=golden+gate+assembly+manual")]
    assert not plain or pinned < plain[0], surfaces


def test_browser_ua_is_not_the_agent_ua():
    assert "Mozilla" in wf._BROWSER_UA
    assert "FlagScale" not in wf._BROWSER_UA


def test_auto_search_lists_titles_and_puts_vendor_host_first(monkeypatch):
    body = (
        '<li class="b_algo"><h2><a href="https://unrelated.example.org/x">Portal</a></h2>'
        "<p>news</p></li>"
        '<li class="b_algo"><h2><a href="https://www.vendor.com/manual-page">'
        "Manual</a></h2><p>the document</p></li>"
    )

    class _Resp:
        status_code = 200
        encoding = "utf-8"
        content = body.encode()

        def raise_for_status(self):
            return None

    class _Session:
        trust_env = True

        def get(self, *a, **k):
            return _Resp()

    tool = wf.WebFetchTool()
    monkeypatch.setattr(wf.requests, "Session", lambda *a, **k: _Session())
    out = tool._auto_search_for("https://www.vendor.com/manual-page")
    assert "title:" in out, out
    assert out.index("www.vendor.com/manual-page") < out.index("unrelated.example.org"), out


def test_sibling_mirror_rewrites_host_and_returns_body(monkeypatch):
    seen = {}

    class _Resp:
        status_code = 200
        encoding = "utf-8"
        content = b"Sitemap: https://www.vendor.com/sitemap.xml"

        headers = {"Content-Type": "text/plain"}

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=8192):
            yield self.content

    class _Session:
        trust_env = True

        def get(self, u, **k):
            seen["url"] = u
            return _Resp()

    tool = wf.WebFetchTool()
    monkeypatch.setattr(wf.requests, "Session", lambda *a, **k: _Session())
    got = tool._sibling_mirror("https://www.vendor.com/robots.txt")
    assert got is not None
    # Contract: (rendered_text, mirror_url) — the probe already rendered the
    # body, so handing back the response object would let the caller read a
    # consumed stream a second time.
    text, alt = got
    assert alt.endswith("/robots.txt")
    assert "vendor" in alt and alt.split("//")[1].split("/")[0] != "www.vendor.com", alt
