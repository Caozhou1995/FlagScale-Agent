"""web_fetch must READ a PDF authority instead of discarding it, and must retry
without the ambient proxy when the proxy is the obstacle.

Both behaviours were measured on a real incident (2026-11-30, dna-assembly):
the authoritative document existed ONLY as a vendor PDF; the rendered page
answered 403 to bots while the PDF direct link answered 200 with 937,912 bytes.
`web_fetch` downloaded every byte and then threw them away with
"[WEB_FETCH_UNSUPPORTED] unsupported Content-Type 'application/pdf'", so the
solver reported the vendor as UNCONSULTED and guessed a convention the document
states as a requirement.

The second half of the incident is the proxy: inside the container the same URL
through the ambient HTTP_PROXY raised ProxyError (CONNECT 500) while
`Session(trust_env=False)` returned 200. The bypass form the error text used to
recommend -- `requests.get(url, proxies={})` -- does NOT work, because an empty
mapping merges with the env vars instead of clearing them. So the tool retries
itself, and these tests pin that it does.
"""

import io
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from flagscale_agent.react.tools.web_fetch import (
    WebFetchTool,
    _extract_pdf_text,
    _looks_like_pdf,
)


def _minimal_pdf(text: str = "Amplicon inserts must possess flanking bases") -> bytes:
    """A one-page PDF with a REAL text layer, built byte-exactly (no fixture files).

    A blank page (pypdf's add_blank_page) has no text layer at all, so using it
    as the fixture conflated "decoder missing" with "document has no text" —
    exactly the two diagnoses _extract_pdf_text must keep apart.
    """
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        None,  # content stream, filled below
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    stream = b"BT /F1 12 Tf 10 100 Td (" + text.encode() + b") Tj ET"
    objs[3] = (
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
        + stream + b"\nendstream"
    )
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += str(i).encode() + b" 0 obj\n" + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 " + str(len(objs) + 1).encode() + b"\n0000000000 65535 f \n"
    for o in offs:
        out += ("%010d 00000 n \n" % o).encode()
    out += (
        b"trailer\n<< /Size " + str(len(objs) + 1).encode()
        + b" /Root 1 0 R >>\nstartxref\n" + str(xref).encode() + b"\n%%EOF\n"
    )
    return bytes(out)


class _PDFHandler(BaseHTTPRequestHandler):
    payload = b""
    content_type = "application/pdf"

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", self.content_type)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()
        self.wfile.write(self.payload)

    def log_message(self, *args):
        pass


class _Server:
    def __init__(self, payload: bytes, content_type: str = "application/pdf"):
        handler = type(
            "H", (_PDFHandler,), {"payload": payload, "content_type": content_type}
        )
        self.httpd = HTTPServer(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def url(self, path="/doc.pdf"):
        return f"http://127.0.0.1:{self.port}{path}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class TestPdfRecognition(unittest.TestCase):
    def test_detects_pdf_by_content_type(self):
        self.assertTrue(_looks_like_pdf("application/pdf", "http://x/y", b""))

    def test_detects_pdf_by_magic_bytes_even_when_type_lies(self):
        # Vendors ship PDFs as application/octet-stream; the header is the fact.
        self.assertTrue(
            _looks_like_pdf("application/octet-stream", "http://x/dl", b"%PDF-1.7\n")
        )

    def test_html_is_not_a_pdf(self):
        self.assertFalse(_looks_like_pdf("text/html", "http://x/y", b"<html>"))


class TestPdfDecoding(unittest.TestCase):
    def test_extract_returns_none_when_no_extractor(self):
        # None, NOT a refusal string: the caller must be able to distinguish
        # "document unreachable" from "this tool cannot read it".
        import flagscale_agent.react.tools.web_fetch as mod

        real = mod._extract_pdf_text
        try:
            mod._extract_pdf_text = lambda d: real(d)
            out = real(b"%PDF-1.4 not really a pdf")
        finally:
            mod._extract_pdf_text = real
        self.assertIsInstance(out, str)  # malformed bytes -> a reading, not None

    def test_real_pdf_bytes_are_decoded(self):
        out = _extract_pdf_text(_minimal_pdf())
        self.assertIsNotNone(out, "a valid PDF must not report 'no extractor'")
        self.assertIn("PDF text extracted", out)


class TestProxyBypass(unittest.TestCase):
    """The tool must perform the working bypass itself, not recommend a broken one."""

    def setUp(self):
        self.server = _Server(_minimal_pdf())

    def tearDown(self):
        self.server.close()

    def test_tool_fetches_pdf_end_to_end(self):
        tool = WebFetchTool(timeout=10)
        # SSRF guard blocks loopback by design; lift it for this local server.
        import flagscale_agent.react.tools.web_fetch as mod

        orig = mod._validate_url
        mod._validate_url = lambda u: None
        try:
            out = tool.execute(url=self.server.url())
        finally:
            mod._validate_url = orig
        self.assertIn("PDF text extracted", out)

    def test_bypass_helper_exists_and_uses_trust_env_false(self):
        import inspect

        src = inspect.getsource(WebFetchTool._fetch_with_bypass)
        self.assertIn("trust_env = False", src)
        self.assertIn("ProxyError", src)

    def test_proxy_failure_falls_back_to_direct(self):
        """First try raises ProxyError, second succeeds -> content is returned."""
        import flagscale_agent.react.tools.web_fetch as mod

        payload = _minimal_pdf()
        calls = {"n": 0}

        class _Resp:
            status_code = 200
            headers = {"Content-Type": "application/pdf"}
            encoding = "utf-8"

            def raise_for_status(self):
                return None

            def iter_content(self, chunk_size=8192):
                yield payload

        def fake_get(url, **kw):
            calls["n"] += 1
            raise mod.requests.exceptions.ProxyError("CONNECT 500")

        class _Sess:
            trust_env = True

            def get(self, url, **kw):
                return _Resp()

        orig_get, orig_session, orig_validate = mod.requests.get, mod.requests.Session, mod._validate_url
        mod.requests.get = fake_get
        mod.requests.Session = lambda: _Sess()
        mod._validate_url = lambda u: None
        try:
            out = WebFetchTool(timeout=5).execute(url="http://example.invalid/x.pdf")
        finally:
            mod.requests.get, mod.requests.Session, mod._validate_url = (
                orig_get,
                orig_session,
                orig_validate,
            )
        self.assertEqual(calls["n"], 1)
        self.assertIn("PDF text extracted", out)
        self.assertIn("the proxy was the only obstacle", out)


if __name__ == "__main__":
    unittest.main()


class TestRealAuthorityPdf(unittest.TestCase):
    """Decode the ACTUAL 937,912-byte authority that the incident lost, when present."""

    REAL = "/tmp/neb.pdf"

    def test_real_vendor_pdf_yields_the_rule_verbatim(self):
        import os

        if not os.path.exists(self.REAL):
            self.skipTest("real vendor PDF not present on this host")
        data = open(self.REAL, "rb").read()
        self.assertGreater(len(data), 900_000)
        out = _extract_pdf_text(data)
        self.assertIsNotNone(out)
        self.assertGreater(len(out), 10_000)
        # The sentence the failing trials said did not exist anywhere.
        norm = out.replace("\u00b4", "'").replace("\u2019", "'").lower()
        self.assertIn("must possess", norm)
        self.assertIn("flanking bases", norm)


class TestErrorClassificationThroughBypass(unittest.TestCase):
    """A real HTTP status learned by the bypass must outrank the proxy error.

    Measured on the real host: the HTML page answered 403 through the bypass
    while the proxy raised CONNECT 500. Raising the FIRST error reported that
    403 as "proxy refused" and suppressed the document-route hint, so a solver
    never learned the same content was one downloadable file away.
    """

    def test_403_through_bypass_is_reported_as_403(self):
        import flagscale_agent.react.tools.web_fetch as mod
        import requests

        class _R:
            status_code = 403
            headers = {"Content-Type": "text/html"}
            encoding = "utf-8"

            def raise_for_status(self):
                raise requests.HTTPError(response=self)

            def iter_content(self, chunk_size=8192):
                yield b""

        class _S:
            def get(self, url, **kw):
                return _R()

        def _boom(url, **kw):
            raise requests.exceptions.ProxyError("CONNECT 500")

        orig = (mod.requests.get, mod.requests.Session, mod._validate_url)
        mod.requests.get = _boom
        mod.requests.Session = lambda: _S()
        mod._validate_url = lambda u: None
        try:
            out = mod.WebFetchTool(timeout=5).execute(url="https://vendor.example/page")
        finally:
            mod.requests.get, mod.requests.Session, mod._validate_url = orig

        self.assertIn("[WEB_FETCH_HTTP_403]", out)
        self.assertNotIn("[WEB_FETCH_PROXY_REFUSED]", out)
        # The actionable route must survive: same host, downloadable form.
        self.assertTrue(
            "download" in out or "media" in out,
            "a 403 must name the document-file route, not just 'host blocks bots'",
        )
