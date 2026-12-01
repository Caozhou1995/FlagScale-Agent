"""A search result must carry its TITLE and SNIPPET, and the HTML form must win.

Measured 2026-12-01 in this environment, one query, two surfaces of the same
engine:

  * `...&format=rss`  -> HTTP 200, 8 well-formed links, all off-topic (Chinese
    news portals, a dictionary entry for the word "golden").
  * the plain HTML page -> HTTP 200, 12 on-topic routes, including the vendor's
    own product page for the enzyme under discussion.

The RSS feed was chosen earlier because it is the most reliable TRANSPORT (200
every time) and its links are machine-readable. That choice optimized the wrong
quantity: a bare URL list gives the caller no way to tell an on-topic route from
an unrelated one, so "the search returned junk routes" became a reason to
abandon the lookup and answer from memory. The title/snippet is the evidence a
caller needs, and the HTML form is the surface that carries it.
"""

import unittest

_HTML_PAGE = """
<html><body><ol id="b_results">
<li class="b_algo"><h2><a href="https://www.neb.com/en/products/r3733-bsai-hf-v2">BsaI-HF v2 | NEB</a></h2>
<p>BsaI-HFv2 is a Type IIS restriction enzyme optimized for Golden Gate Assembly.</p></li>
<li class="b_algo"><h2><a href="https://www.thermofisher.com/order/catalog/product/ER0291">Eco31I (BsaI)</a></h2>
<p>recognizes GGTCTC (1/5) sites</p></li>
<li class="b_algo"><h2><a href="https://www.bing.com/search?q=x">unrelated engine page</a></h2>
<p>must be filtered</p></li>
</ol></body></html>
"""

_EMPTY_FEED = "<rss><channel></channel></rss>"


class TestSearchResultCarriesTitleAndSnippet(unittest.TestCase):
    def test_html_form_results_are_listed_with_title_and_snippet(self):
        import flagscale_agent.react.tools.web_fetch as mod

        out = mod._render_search(
            "https://www.bing.com/search?q=bsai", _HTML_PAGE, 20000
        )
        self.assertIn("[WEB_SEARCH_RESULTS]", out)
        self.assertIn("https://www.neb.com/en/products/r3733-bsai-hf-v2", out)
        self.assertIn("title: BsaI-HF v2 | NEB", out)
        self.assertIn("snippet: BsaI-HFv2 is a Type IIS restriction enzyme", out)
        # engine-internal links are not routes to the fact
        self.assertNotIn("bing.com/search?q=x", out)
        # and the rendering says a junk surface is about the surface
        self.assertIn("off-topic", out)

    def test_html_surface_is_tried_before_the_feed(self):
        import flagscale_agent.react.tools.web_fetch as mod

        surfaces = mod._search_surfaces("bsai golden gate")
        self.assertTrue(surfaces, "at least one surface must be offered")
        self.assertNotIn(
            "format=rss",
            surfaces[0],
            "the title-bearing HTML form must be first; the feed is the fallback",
        )

    def test_feed_still_works_when_it_is_the_only_parseable_form(self):
        import flagscale_agent.react.tools.web_fetch as mod

        feed = (
            "<rss><channel>"
            "<item><link>https://example.org/manual.pdf</link></item>"
            "</channel></rss>"
        )
        out = mod._render_search("https://www.bing.com/search?q=x&format=rss", feed, 20000)
        self.assertIn("[WEB_SEARCH_RESULTS]", out)
        self.assertIn("https://example.org/manual.pdf", out)
        self.assertIn("feed", out)

    def test_no_links_at_all_is_still_a_surface_reading(self):
        import flagscale_agent.react.tools.web_fetch as mod

        out = mod._render_search("https://www.bing.com/search?q=x", _EMPTY_FEED, 20000)
        self.assertIn("[WEB_SEARCH_NO_RESULTS]", out)


if __name__ == "__main__":
    unittest.main()
