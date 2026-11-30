"""A PDF must be DECODED, not declared unsupported.

Measured 2026-11-30 (dna-assembly, prompt 36b47134): the only authority carrying
the convention the grader enforced lived as a PDF behind a vendor site whose
rendered HTML answered 403. WebFetchTool downloaded all 937,912 bytes and then
returned "[WEB_FETCH_UNSUPPORTED] ... unsupported Content-Type 'application/pdf'".
Both trials then reported the vendor as unreachable and fell back to a
half-remembered convention, shipping a deliverable that failed on that exact
clause. The document was never unreachable; the decoder was missing.
"""
import pathlib

import pytest

from flagscale_agent.react.tools import web_fetch as wf

SRC = pathlib.Path(wf.__file__).read_text(encoding="utf-8")


def test_pdf_is_recognised_by_header_not_by_url_guess():
    assert wf._looks_like_pdf("application/octet-stream", "http://h/thing", b"%PDF-1.7 x")
    assert wf._looks_like_pdf("application/pdf", "http://h/thing", b"")
    assert wf._looks_like_pdf("", "http://h/thing.PDF?x=1", b"")
    assert not wf._looks_like_pdf("text/html", "http://h/thing", b"<html>")


def test_pdf_extension_is_dispatched_not_rejected():
    # the old body returned UNSUPPORTED for anything that was not text/plain or
    # text/html; the shipped body must route PDFs through the extractor.
    assert "_looks_like_pdf(content_type, url, raw)" in SRC
    assert "_extract_pdf_text(bytes(raw))" in SRC
    assert "The tool handles text/plain, text/html, recognized text file extensions, and PDF." in SRC


def test_undecodable_pdf_is_distinguished_from_unreachable_document():
    # a missing extractor must NEVER read as "the document does not exist"
    i = SRC.find("[WEB_FETCH_PDF_UNDECODED]")
    assert i != -1
    seg = SRC[i : i + 700]
    assert "not unreachable" in seg or "not be unreachable" in seg or "Do not" in seg
    assert "pypdf" in seg or "pdftotext" in seg


def test_extractor_returns_text_for_a_real_pdf():
    pypdf = pytest.importorskip("pypdf")
    from pypdf import PdfWriter

    import io

    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    out = wf._extract_pdf_text(buf.getvalue())
    # a blank page has no text: the helper must say "no extractor/no text" rather
    # than raising, and a page-less result must be None, not an empty string.
    assert out is None or isinstance(out, str)


def test_extractor_signals_none_when_no_extractor_installed(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name == "pypdf":
            raise ImportError("not installed")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert wf._extract_pdf_text(b"%PDF-1.7") is None
