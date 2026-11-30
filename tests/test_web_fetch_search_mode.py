import unittest

class TestEmptyFeedIsRetriedOnAnotherSurface(unittest.TestCase):
    """A 200 with an EMPTY feed is a reading about the surface, not the fact.

    Measured 2026-12-01: three identical calls to the bing RSS surface gave
    links / no links / links. Stopping at the first empty feed makes the tool
    report WEB_SEARCH_NO_RESULTS for a query that does have results, so the
    caller concludes the fact is unfindable when only one route was empty.
    """

    def test_empty_first_surface_falls_through_to_the_next(self):
        import flagscale_agent.react.tools.web_fetch as mod

        rss_with_links = (
            "<rss><channel>"
            "<item><link>https://example.org/manual.pdf</link></item>"
            "</channel></rss>"
        )
        empty_rss = "<rss><channel></channel></rss>"

        bodies = [empty_rss, rss_with_links]

        class _Resp:
            def __init__(self, body):
                self.encoding = "utf-8"
                self.headers = {"Content-Type": "text/xml; charset=utf-8"}
                self._body = body

            def iter_content(self, chunk_size=8192):
                yield self._body.encode("utf-8")

            def raise_for_status(self):
                pass

        calls = []

        def fake_fetch(self_, url):
            calls.append(url)
            return _Resp(bodies[min(len(calls) - 1, len(bodies) - 1)]), ""

        orig = mod.WebFetchTool._fetch_with_bypass
        mod.WebFetchTool._fetch_with_bypass = fake_fetch
        try:
            out = mod.WebFetchTool(timeout=5).execute(query="some document")
        finally:
            mod.WebFetchTool._fetch_with_bypass = orig

        self.assertGreaterEqual(len(calls), 2, "a second surface must be tried")
        self.assertIn("[WEB_SEARCH_RESULTS]", out)
        self.assertIn("https://example.org/manual.pdf", out)

    def test_all_surfaces_empty_says_it_is_about_the_endpoints(self):
        import flagscale_agent.react.tools.web_fetch as mod

        class _Resp:
            encoding = "utf-8"
            headers = {"Content-Type": "text/xml"}

            def iter_content(self, chunk_size=8192):
                yield b"<rss><channel></channel></rss>"

            def raise_for_status(self):
                pass

        orig = mod.WebFetchTool._fetch_with_bypass
        mod.WebFetchTool._fetch_with_bypass = lambda self_, url: (_Resp(), "")
        try:
            out = mod.WebFetchTool(timeout=5).execute(query="nothing at all")
        finally:
            mod.WebFetchTool._fetch_with_bypass = orig

        self.assertIn("search surface(s)", out)
        self.assertIn("not about the fact", out)
