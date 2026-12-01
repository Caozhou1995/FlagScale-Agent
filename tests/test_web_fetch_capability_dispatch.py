# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Which responses this tool treats as READABLE, decided from the bytes.

Every test here replaces a list with a measurement:

  1. `_render` used to dispatch on a Content-Type whitelist, so a type nobody
     enumerated ended as UNSUPPORTED — a statement about the tool's table, not
     about the bytes.
  2. A document was accepted from a same-host discovery only when its URL
     ended in an extension the code knew, so a plain-text or extensionless file
     was invisible however readable it was.
  3. Recovery ran only inside the HTTP-error path. The commonest refusal here
     is not a status at all — the host answers 200 with a JavaScript shell.

Each test is written so it goes RED if the measurement is replaced by a list
again.
"""

import pytest
import requests

from flagscale_agent.react.tools import web_fetch as wf


class _Resp:
    """Minimal stand-in for a streamed requests Response."""

    def __init__(self, body: bytes, ctype: str = ""):
        self.content = body
        self.headers = {"Content-Type": ctype} if ctype else {}
        self.encoding = "utf-8"
        self.text = body.decode("utf-8", errors="replace")

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self.content), chunk_size):
            yield self.content[i:i + chunk_size]


# ── 1. readable is measured, not enumerated ────────────────────────────


def test_unenumerated_text_type_is_returned():
    """A type the tool never listed must still come back as its text."""
    tool = wf.WebFetchTool()
    body = b"site,enzyme,overhang\nggtctc,bsai,gatc\n" * 40
    out = tool._render("http://x/table.csv", _Resp(body, "text/csv"))
    assert "ggtctc,bsai,gatc" in out
    assert "[WEB_FETCH_UNSUPPORTED]" not in out


def test_json_and_missing_content_type_are_returned():
    tool = wf.WebFetchTool()
    payload = b'{"rule": "amplicon inserts must possess flanking bases"}' * 20
    assert "flanking bases" in tool._render("http://x/a.json", _Resp(payload, "application/json"))
    assert "flanking bases" in tool._render("http://x/a", _Resp(payload))


def test_true_binary_is_still_refused_and_says_why():
    """The check must be able to go RED: real binary stays unreadable."""
    tool = wf.WebFetchTool()
    binary = bytes(range(256)) * 400
    out = tool._render("http://x/blob.bin", _Resp(binary, "application/octet-stream"))
    assert out.startswith("[WEB_FETCH_UNSUPPORTED]")
    # The message must locate the obstacle in the PAYLOAD, not in the table:
    # telling the caller "this type is not supported" sends it looking for a
    # converter for a format nobody claimed the document was in.
    assert "BINARY payload" in out
    assert "not about the document being" in out


def test_readable_share_separates_text_from_binary():
    """The measurement itself, at both ends and on non-ASCII text."""
    assert wf._readable_share(b"plain ascii prose " * 100) > 0.99
    assert wf._readable_share(bytes(range(256)) * 100) < 0.85
    assert wf._readable_share(b"") == 0.0
    # A UTF-8 document is mostly high bytes; an ASCII-only test would call a
    # perfectly readable CJK page binary.
    cjk = "引物设计必须保留侧翼碱基".encode("utf-8") * 50
    assert wf._readable_share(cjk) > 0.85


# ── 2. a discovered document counts by capability, not by extension ────


@pytest.mark.parametrize(
    "doc_url,ctype,body",
    [
        ("http://same.host/doc.txt", "text/plain", b"amplicon inserts must possess flanking bases\n" * 30),
        ("http://same.host/download/9f3", "text/csv", b"pos,base\n1,g\n2,a\n" * 30),
        # Extensionless, and served with a type nobody enumerated: this is the
        # shape an extension list cannot see at all.
        ("http://same.host/files/manual", "application/octet-stream", b"%PDF-1.4\nnot really\n" * 5),
    ],
)
def test_403_recovery_accepts_any_format_that_decodes(monkeypatch, doc_url, ctype, body):
    """A same-host document is accepted because it READS, not because of its name."""
    import requests

    tool = wf.WebFetchTool()

    def fake_bypass(url):
        err = requests.HTTPError("403 Client Error")
        err.response = type("R", (), {"status_code": 403})()
        raise err

    def fake_recover(url, **_kw):
        return doc_url, "the recovered document text " * 10

    monkeypatch.setattr(tool, "_fetch_with_bypass", fake_bypass)
    monkeypatch.setattr(tool, "_recover_document", fake_recover)
    monkeypatch.setattr(tool, "_same_host_document", lambda url: None)
    monkeypatch.setattr(tool, "_sibling_mirror", lambda url: None)
    monkeypatch.setattr(tool, "_auto_search_for", lambda url: "")
    monkeypatch.setattr(tool, "_note_failure", lambda url: "")

    out = tool.execute(url="http://same.host/product/page.html")
    assert doc_url in out
    assert "recovered document text" in out


def test_same_host_probe_accepts_an_extensionless_candidate(monkeypatch):
    """The discovery probe must not filter candidates by extension.

    The candidate is extensionless AND served with a type nobody enumerated,
    which is exactly the shape an extension list cannot see. It is accepted
    only because its bytes decode.
    """
    import requests

    tool = wf.WebFetchTool()
    probed = []

    def fake_get(url, **kw):
        probed.append(url)
        if "robots.txt" in url or "sitemap.xml" in url:
            raise requests.RequestException("no sitemap")
        if "/manual" in url:
            return _Resp(b"the document body text " * 20, "application/octet-stream")
        raise requests.RequestException("404")

    class _Session:
        trust_env = False
        get = staticmethod(fake_get)

    monkeypatch.setattr(wf.requests, "Session", lambda: _Session())

    out = tool._same_host_document("http://same.host/product/manual.html")
    assert any("/manual" in u for u in probed), (
        f"the extensionless candidate was never probed: {probed}"
    )
    assert out is not None, "a readable extensionless document was rejected"
    assert out[1].endswith("/manual")


# ── 3. an unreadable 200 triggers the same recovery as a refusal ───────


@pytest.mark.parametrize(
    "marker",
    [
        "[WEB_FETCH_UNSUPPORTED]",
        "[WEB_FETCH_PDF_UNDECODED]",
        "[WEB_FETCH_PDF_NO_TEXT]",
    ],
)
def test_unreadable_200_recovers_the_document(monkeypatch, marker):
    """200 + nothing readable must not be reported as 'done'."""
    tool = wf.WebFetchTool()

    monkeypatch.setattr(tool, "_fetch_with_bypass", lambda url: (_Resp(b"<html></html>", "text/html"), ""))
    monkeypatch.setattr(tool, "_render", lambda url, resp, note="": f"{marker} nothing here")
    monkeypatch.setattr(
        tool, "_recover_document",
        lambda url: ("http://same.host/doc", "the real document text " * 10),
    )
    monkeypatch.setattr(tool, "_note_failure", lambda url: "")

    out = tool.execute(url="http://same.host/product/page.html")
    assert "the real document text" in out
    assert "answered 200 but its response carried no readable content" in out


def test_a_readable_200_never_spends_the_recovery(monkeypatch):
    """The positive bound: a page that DID read must not be replaced."""
    tool = wf.WebFetchTool()
    called = []

    monkeypatch.setattr(tool, "_fetch_with_bypass", lambda url: (_Resp(b"<html>x</html>", "text/html"), ""))
    monkeypatch.setattr(tool, "_render", lambda url, resp, note="": "a genuine page body " * 10)
    monkeypatch.setattr(tool, "_recover_document", lambda url: called.append(url))
    monkeypatch.setattr(tool, "_note_failure", lambda url: "")

    out = tool.execute(url="http://same.host/product/page.html")
    assert "a genuine page body" in out
    assert called == [], "recovery ran on a page that was already readable"


# ── 4. recovery is a RELATION, not "anything readable" ─────────────────


def test_unrelated_slug_never_recovers_another_document(monkeypatch):
    """A host's other documents must not answer for an unrelated page.

    Measured on a local host that owned exactly one real document: a 404 on the
    slug `nothing-here` recovered that document anyway, because the candidate
    merely decoded and sat on a /files/ path. Returning the wrong document as
    authoritative is worse than returning the refusal, so a candidate must
    share an identifying token with the refused URL.
    """
    tool = wf.WebFetchTool()

    class _NotFound(Exception):
        pass

    class _Session:
        trust_env = False

        def get(self, u, **kw):
            import requests
            if u.endswith("/robots.txt"):
                raise requests.RequestException("no")
            if u.endswith("/sitemap.xml"):
                return _Resp(
                    b'<?xml version="1.0"?><urlset><url><loc>'
                    b'http://same.host/files/manuale1601</loc></url></urlset>',
                    "application/xml",
                )
            if "manuale1601" in u:
                return _Resp(b"a document about a completely different product " * 20,
                             "application/octet-stream")
            raise requests.RequestException("404")

    monkeypatch.setattr(wf.requests, "Session", lambda: _Session())
    out = tool._same_host_document("http://same.host/product/nothing-here.html")
    assert out is None, f"an unrelated document answered for this page: {out}"


def test_related_slug_still_recovers(monkeypatch):
    """The positive bound: a page whose own slug matches still recovers.

    Without this half, the previous test would also pass on a function that
    never recovers anything at all.
    """
    tool = wf.WebFetchTool()

    class _Session:
        trust_env = False

        def get(self, u, **kw):
            import requests
            if u.endswith("/robots.txt"):
                raise requests.RequestException("no")
            if u.endswith("/sitemap.xml"):
                return _Resp(
                    b'<?xml version="1.0"?><urlset><url><loc>'
                    b'http://same.host/files/manuale1601</loc></url></urlset>',
                    "application/xml",
                )
            if "manuale1601" in u:
                return _Resp(b"amplicon inserts must possess flanking bases " * 20,
                             "application/octet-stream")
            raise requests.RequestException("404")

    monkeypatch.setattr(wf.requests, "Session", lambda: _Session())
    out = tool._same_host_document("http://same.host/product/manuale1601.html")
    assert out is not None
    text, found = out
    assert "manuale1601" in found
    assert "flanking bases" in text


# ── 5. the readable test must survive a mid-character sample cut ───────


def test_cjk_document_is_not_binary_at_any_cut_position():
    """A UTF-8 sample cut inside a character must not flip the verdict.

    Measured by an independent reviewer on the first version of this function:
    a 156 KB CJK page with no Content-Type scored readable=0.0002, because the
    fixed 64 KiB sample ended inside a multi-byte sequence, the decode raised,
    and the ASCII fallback counted every high byte as binary. For CJK text that
    is roughly a one-in-three chance per sample — the page's language was not
    the variable, the cut position was.
    """
    cjk = ("引物设计必须保留侧翼碱基以及酶切位点。" * 4000).encode("utf-8")
    bad = [n for n in range(65400, 65700) if wf._readable_share(cjk[:n]) < 0.85]
    assert not bad, f"{len(bad)} cut positions read a CJK page as binary (e.g. {bad[:3]})"
    assert wf._readable_share(cjk) > 0.85


def test_binary_still_rejected_after_the_decoding_fix():
    """The positive bound for the test above: real binary must stay refused."""
    assert wf._readable_share(bytes(range(256)) * 400) < 0.85


# ── 6. sibling hosts are derived structurally, not from a TLD list ─────


def test_sibling_candidates_are_structural_not_a_country_tld(monkeypatch):
    """No bare public suffix may ever be probed as a sibling host.

    Measured on the earlier version: `acme.co.uk` produced the candidate
    `co.cn` (and, after a partial fix, `co.uk`) — the registrable-domain
    computation treated the public suffix's label as the domain, and the one
    hardcoded country TLD made the whole path fire only for CN vendors.
    """
    from urllib.parse import urlparse

    import requests

    seen = []

    class _S:
        trust_env = False

        def get(self, u, **kw):
            seen.append(urlparse(u).netloc)
            raise requests.RequestException("nope")

    monkeypatch.setattr(wf.requests, "Session", lambda: _S())
    tool = wf.WebFetchTool()
    cases = {
        "https://acme.co.uk/x": "acme.co.uk",
        "https://docs.acme.com/x": "acme.com",
        "https://www.acme.io/x": "acme.io",
    }
    for url, expect_contains in cases.items():
        seen.clear()
        tool._sibling_mirror(url)
        assert seen, f"no sibling was even probed for {url}"
        assert all(n.count(".") >= 1 for n in seen), f"a bare suffix was probed: {seen}"
        for n in seen:
            assert not (n.startswith("co.") or n == "co.uk"), (
                f"{url} probed the public suffix itself: {seen}"
            )
        assert any(expect_contains in n for n in seen), (
            f"{url} did not probe its own parent domain: {seen}"
        )


def test_short_page_is_a_reading_not_a_refusal(monkeypatch):
    """A short 200 page must be returned as-is, never 'recovered'.

    Measured with a mock returning "Hello world": treating LOW_CONTENT as
    unreadable sent the tool to the real network for a different document, so
    the caller received an unrelated page. Length is not undecodability.
    """
    tool = wf.WebFetchTool()
    called = []

    monkeypatch.setattr(tool, "_fetch_with_bypass",
                        lambda url: (_Resp(b"<html><body><main><p>Hello world</p></main></body></html>",
                                           "text/html"), ""))
    monkeypatch.setattr(tool, "_recover_document", lambda url: called.append(url))

    out = tool.execute(url="https://example.com")
    assert "Hello world" in out
    assert called == [], "a short but readable page triggered a document lookup"


def test_404_is_absent_not_refused_so_unrelated_listing_must_not_answer(monkeypatch):
    """A 404 says the ADDRESS does not exist; it does not say this page has a
    document form. With one unrelated document on the host, recovering it
    answers a different question — measured on a local host owning exactly one
    document, an unrelated 404 slug was "recovered" by it.
    """
    tool = wf.WebFetchTool()
    seen = {}

    def fake_recover(url, trust_host_listing=True):
        seen["trust"] = trust_host_listing
        return None

    monkeypatch.setattr(tool, "_recover_document", fake_recover)

    def fake_bypass(url):
        err = requests.HTTPError("404 Client Error")
        err.response = type("R", (), {"status_code": 404})()
        raise err

    monkeypatch.setattr(tool, "_fetch_with_bypass", fake_bypass)
    out = tool.execute(url="https://example.com/nothing-here.html")
    assert "WEB_FETCH_HTTP_404" in out
    assert seen["trust"] is False, "a 404 was treated as a refusal of an existing page"


def test_403_trusts_the_hosts_own_listing(monkeypatch):
    """A 403 means the page EXISTS behind the refusal, so a document the host
    itself publishes may be its readable form even without a shared token."""
    tool = wf.WebFetchTool()
    seen = {}

    def fake_recover(url, trust_host_listing=True):
        seen["trust"] = trust_host_listing
        return None

    monkeypatch.setattr(tool, "_recover_document", fake_recover)

    def fake_bypass(url):
        err = requests.HTTPError("403 Client Error")
        err.response = type("R", (), {"status_code": 403})()
        raise err

    monkeypatch.setattr(tool, "_fetch_with_bypass", fake_bypass)
    out = tool.execute(url="https://example.com/p/acme-9000.html")
    assert "WEB_FETCH_HTTP_403" in out
    assert seen["trust"] is True, "a 403 must be allowed to trust the host listing"


def test_discovered_document_still_probed_when_all_slots_would_fill(monkeypatch):
    """The probe budget is SHARED, so ranking alone is not enough: an earlier
    version put every token-matching guess ahead of a document the host itself
    listed, and with a 6-candidate cap that document was never probed
    (measured on a local host: page `acme-9000`, document `userguide-install`,
    no shared token). Each class must keep a share of the budget.
    """
    tool = wf.WebFetchTool()
    probed = []

    class _R:
        ok = True
        status_code = 200
        text = ""
        headers = {"Content-Type": "text/plain"}
        encoding = "utf-8"

        def iter_content(self, chunk_size=8192):
            yield b"E1601 manual: Amplicon inserts must possess flanking bases\n" * 40

        def raise_for_status(self):
            pass

    sitemap = ("<?xml version='1.0'?><urlset><url>"
               "<loc>https://example.com/docs/userguide-install</loc>"
               "</url></urlset>")

    class _S:
        trust_env = False

        def get(self, u, **kw):
            probed.append(u)
            if u.endswith("robots.txt"):
                return _R()
            if u.endswith("sitemap.xml"):
                r = _R()
                r.text = sitemap
                return r
            if u.endswith("/docs/userguide-install"):
                return _R()
            raise requests.RequestException("404")

    monkeypatch.setattr(wf.requests, "Session", lambda: _S())
    got = tool._same_host_document("https://example.com/p/acme-9000.html")
    assert got is not None, "the host's own document was never reached"
    assert "userguide-install" in got[1]
    assert any("userguide-install" in u for u in probed)
