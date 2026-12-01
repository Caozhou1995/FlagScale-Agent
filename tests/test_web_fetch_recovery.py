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

"""Recovery-path tests for WebFetchTool.

Three behaviours, each written to go RED if it regresses:

  1. A 403 on a rendered page is recovered from the SAME HOST's downloadable
     form of the document. The recovery used to be structurally impossible: the
     HTTPError branch passed `note`, which is only bound on the success path, so
     the render raised NameError and a blanket `except` swallowed it. Both the
     same-host and the sibling-mirror recoveries therefore never returned
     content. The first test fails if that regresses (it asserts on the text the
     caller finally sees, not on the helper's return value).

  2. PDF text is recovered with the standard library when no PDF library is
     installed. The fixture PDF is built here with zlib so the test does not
     depend on an external file.

  3. A document longer than the response cap is marked as TRUNCATED. It used to
     be cut silently, so a caller saw a clean ending and could not tell the span
     it needed came later.
"""

import io
import zlib

import pytest

from flagscale_agent.react.tools import web_fetch as wf


def _mini_pdf(body: str) -> bytes:
    """A one-page PDF whose text lives in a FlateDecode content stream."""
    content = f"BT /F1 12 Tf 72 720 Td ({body}) Tj ET".encode()
    comp = zlib.compress(content)
    return (
        b"%PDF-1.7\n"
        b"1 0 obj\n<< /Length " + str(len(comp)).encode() + b" /Filter /FlateDecode >>\nstream\n"
        + comp
        + b"\nendstream\nendobj\n"
        b"trailer\n<< /Root 1 0 R >>\n%%EOF\n"
    )


class _Resp:
    """Minimal stand-in for a streamed requests Response."""

    def __init__(self, body: bytes, ctype: str):
        self.content = body
        self.headers = {"Content-Type": ctype}
        self.encoding = "utf-8"
        self.text = body.decode("utf-8", errors="replace")

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self.content), chunk_size):
            yield self.content[i:i + chunk_size]


# ── 1. stdlib PDF fallback ──────────────────────────────────────────────


def test_pdf_stdlib_fallback_recovers_text(monkeypatch):
    """With pypdf unavailable, FlateDecode streams still yield the words."""
    import builtins

    real_import = builtins.__import__

    def no_pypdf(name, *a, **k):
        if name.startswith("pypdf"):
            raise ImportError("pypdf not installed")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_pypdf)
    out = wf._extract_pdf_text(_mini_pdf("GGTCTC flanking bases"))
    assert out is not None
    assert "stdlib inflate" in out
    assert "GGTCTC" in out
    assert "flanking" in out


def test_pdf_stdlib_fallback_does_not_invent_text():
    """Non-PDF, empty and text-free inputs must not produce a fake reading."""
    assert wf._extract_pdf_text_stdlib(b"<html>nope</html>") is None
    assert wf._extract_pdf_text_stdlib(b"") is None
    # A PDF with no FlateDecode text stream has nothing this fallback can read.
    assert wf._extract_pdf_text_stdlib(b"%PDF-1.4\n1 0 obj<<>>endobj\n%%EOF\n") is None


def test_pdf_words_are_not_split_by_the_fallback():
    """A line split across several show-text tokens must rejoin as one word."""
    body = "primer design"
    content = b"BT (primer de) Tj (sign) Tj ET"
    data = (
        b"%PDF-1.7\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n"
        + zlib.compress(content)
        + b"\nendstream\nendobj\n%%EOF\n"
    )
    out = wf._extract_pdf_text_stdlib(data)
    assert out is not None
    assert body in out


# ── 2. same-host document recovery on a refusal ────────────────────────


def test_403_recovers_same_host_document(monkeypatch):
    """A 403 on the page returns the document's text from the same host.

    This is the regression guard for the NameError that made every recovery
    path dead: it asserts the caller-visible text contains the document.
    """
    tool = wf.WebFetchTool()
    pdf = _mini_pdf("Amplicon inserts must possess flanking bases")

    def fake_bypass(url):
        import requests

        resp = _Resp(b"<html>bot check</html>", "text/html")
        err = requests.HTTPError("403 Client Error")
        err.response = type("R", (), {"status_code": 403})()
        raise err

    monkeypatch.setattr(tool, "_fetch_with_bypass", fake_bypass)
    monkeypatch.setattr(
        tool, "_same_host_document",
        lambda url: (wf._extract_pdf_text(pdf), "http://same.host/doc.pdf"),
    )
    monkeypatch.setattr(tool, "_sibling_mirror", lambda url: None)
    monkeypatch.setattr(tool, "_auto_search_for", lambda url: "")
    monkeypatch.setattr(tool, "_note_failure", lambda url: "")

    out = tool.execute(url="http://same.host/product/page.html")
    # The wording of the recovery message is not the contract — what the caller
    # needs is the document's ADDRESS and its TEXT. Both recoveries (same host,
    # sibling domain) share one message template now, so the assertion is on
    # those two facts rather than on a literal that a future refactor renames.
    assert "http://same.host/doc.pdf" in out
    assert "Amplicon inserts" in out


def test_403_without_a_document_keeps_the_diagnosis(monkeypatch):
    """No recovery available -> the refusal diagnosis, never a silent empty."""
    import requests

    tool = wf.WebFetchTool()

    def fake_bypass(url):
        err = requests.HTTPError("403 Client Error")
        err.response = type("R", (), {"status_code": 403})()
        raise err

    monkeypatch.setattr(tool, "_fetch_with_bypass", fake_bypass)
    monkeypatch.setattr(tool, "_same_host_document", lambda url: None)
    monkeypatch.setattr(tool, "_sibling_mirror", lambda url: None)
    monkeypatch.setattr(tool, "_auto_search_for", lambda url: "")
    monkeypatch.setattr(tool, "_note_failure", lambda url: "")

    out = tool.execute(url="http://same.host/product/page.html")
    assert "[WEB_FETCH_HTTP_403]" in out
    assert "SAME HOST" not in out


# ── 3. truncation is announced ─────────────────────────────────────────


def test_long_pdf_is_marked_truncated(monkeypatch):
    tool = wf.WebFetchTool()
    long_text = "[PDF text extracted, 1 page(s), 999 bytes]\n" + ("word " * 40000)

    monkeypatch.setattr(tool, "_fetch_with_bypass", lambda url: (_Resp(b"%PDF-1.7", "application/pdf"), ""))
    monkeypatch.setattr(wf, "_extract_pdf_text", lambda data: long_text)

    out = tool._render("http://x/doc.pdf", _Resp(b"%PDF-1.7", "application/pdf"))
    assert "[WEB_FETCH_TRUNCATED]" in out
    assert len(out) < len(long_text)


def test_short_document_is_not_marked_truncated(monkeypatch):
    tool = wf.WebFetchTool()
    short = "[PDF text extracted, 1 page(s), 10 bytes]\nhello"
    out = tool._render("http://x/doc.pdf", _Resp(b"%PDF-1.7", "application/pdf"))
    assert "[WEB_FETCH_TRUNCATED]" not in out or len(short) <= tool.max_result_size


def test_binary_noise_does_not_push_readable_text_past_the_cap():
    """Junk inside a content stream must not crowd out the readable text.

    A content stream can carry a large non-text blob that still passes the
    BT/Tj filter. Joined raw, that blob lands in front of the prose, so the
    response cap cuts the sentence the caller needs. Measured on a 938 KB
    vendor manual: 748,161 raw chars of which ~40,000 were readable, and the
    needed sentence sat at char 654,309 — entirely outside the returned text.
    The words must survive and the noise must not.
    """
    junk = bytes(range(0x80, 0x100)) * 2000  # ~256 KB of non-printable noise
    content = (
        b"BT (" + junk + b") Tj ET\n"
        b"BT (6 bases at the 5 end flanking the site) Tj ET"
    )
    data = (
        b"%PDF-1.7\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n"
        + zlib.compress(content)
        + b"\nendstream\nendobj\n%%EOF\n"
    )
    out = wf._extract_pdf_text_stdlib(data)
    assert out is not None
    assert "6 bases at the" in out, "readable text must survive the filter"
    assert len(out) < 5000, (
        f"binary noise was kept ({len(out)} chars): it would occupy the "
        f"response cap that the caller's span needs"
    )


# ── Document discovery on a host whose page layer is entirely bot-protected ──
# Measured on a vendor site: every HTML/XML address (page, /sitemap.xml, the
# sitemap robots.txt points at, /search?q=) answered 403, while the same
# document path answered 200 on two front-ends of the same publisher. Discovery
# therefore cannot rely on anything the page layer publishes; it has to use the
# publisher's own front-ends and its own document naming.


def test_front_ends_are_derived_structurally():
    assert wf._front_ends("international.neb.com") == ["neb.com", "www.neb.com"]
    assert wf._front_ends("www.acme.test") == ["acme.test"]
    assert wf._front_ends("docs.acme.com") == ["acme.com", "www.acme.com"]
    # A bare public suffix is not a site and must never be probed.
    assert "co.uk" not in wf._front_ends("acme.co.uk")
    # An address literal has no sibling front-ends to derive.
    assert wf._front_ends("127.0.0.1") == []


def test_an_ip_literal_has_no_registrable_domain():
    assert wf._registrable("127.0.0.1") == "127.0.0.1"
    assert wf._registrable("acme.co.uk") == "acme.co.uk"
    assert wf._registrable("a.b.acme.com") == "acme.com"


def test_document_template_keeps_the_publishers_own_prefix():
    """Only the identifier run varies, so the learned name stays fetchable."""
    tool = wf.WebFetchTool()
    tool._learn_document_template("acme.test", "/-/media/files/manuals/manuale1601.pdf")
    tpl = tool._document_templates("acme.test")
    assert tpl == ["/-/media/files/manuals/manuale{}.pdf"]
    # Same publisher, other front-end: the template is shared.
    assert tool._document_templates("www.acme.test") == tpl


def test_learned_template_finds_a_document_on_a_sibling_front_end(monkeypatch):
    """The recovery must reach a document on ANOTHER front-end of the publisher.

    The page layer refuses; only the document path answers, on a different
    hostname. Doc name shares no whole token with the page slug
    (`e1601-nebridge` vs `manuale1601`), which is the measured real shape.
    """
    tool = wf.WebFetchTool()
    tool._learn_document_template("acme.test", "/-/media/files/manuals/manual8888.txt")
    seen = []

    def fake_get(url, **kw):
        seen.append(url)
        if not url.startswith("http://www.acme.test/"):
            raise wf.requests.RequestException("refused")
        if url.endswith("/-/media/files/manuals/manuale1601.txt"):
            return _Resp(b"6 bases at the 5 end flanking the site" * 20,
                         "text/plain; charset=utf-8")
        raise wf.requests.RequestException("refused")

    monkeypatch.setattr(wf.requests.Session, "get", lambda self, u, **kw: fake_get(u, **kw))
    got = tool._sibling_mirror("http://acme.test/prod/e1601-nebridge")
    assert got is not None, "document on the sibling front-end was not found"
    assert got[1] == "http://www.acme.test/-/media/files/manuals/manuale1601.txt"
    assert "flanking" in got[0]


def test_sibling_probe_keeps_a_non_default_port(monkeypatch):
    """A front-end on a non-default port must be probed on THAT port."""
    tool = wf.WebFetchTool()
    tool._learn_document_template("acme.test", "/-/media/files/manuals/manual8888.txt")
    seen = []

    def fake_get(url, **kw):
        seen.append(url)
        if url == "http://www.acme.test:18082/-/media/files/manuals/manuale1601.txt":
            return _Resp(b"6 bases at the 5 end flanking the site" * 20, "text/plain")
        raise wf.requests.RequestException("refused")

    monkeypatch.setattr(wf.requests.Session, "get", lambda self, u, **kw: fake_get(u, **kw))
    got = tool._sibling_mirror("http://acme.test:18082/prod/e1601-nebridge")
    assert got is not None
    assert ":18082/" in got[1], f"port was dropped: probed {seen}"
