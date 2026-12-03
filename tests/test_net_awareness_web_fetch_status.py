"""web_fetch refusal detection must read the TOOL'S STATUS, never the page body.

Two measured defects this pins down (both on the same input class, opposite
senses):

  1. MISS — the real marker `[WEB_FETCH_HTTP_403]` was not detected, because
     the old body-wide scanner tokenises `WEB_FETCH_HTTP_403` as ONE token
     (underscore is a word character), so the bare code never appeared.
  2. FALSE HIT — a SUCCESSFUL fetch whose page prose mentioned "HTTP 403" or
     "404" was reported as refused, telling the agent it had gained nothing
     while it was holding the document. That trains the opposite of the
     behaviour the reminder exists to produce.

The fix gives web_fetch its own predicate that reads only the tool's
structured status lines. Page content can say anything.
"""
from flagscale_agent.react.guard.net_awareness import (
    _looks_refused,
    _web_fetch_refused,
)


def test_real_marker_is_detected():
    assert _web_fetch_refused("[WEB_FETCH_HTTP_403] https://x is REACHABLE but answered HTTP 403")


def test_recovered_document_also_reads_as_refused_transfer():
    # The transfer was refused even though the tool then found the document.
    assert _web_fetch_refused(
        "[web_fetch] https://x refused this request (HTTP 403), but "
        "https://x/doc.pdf served the document form of the same page — "
        "this tool already fetched it for you:\n\nTEXT"
    )


def test_successful_page_mentioning_status_codes_is_not_a_refusal():
    body = (
        "Golden Gate assembly. A missing fragment shows 404 errors in the log. "
        "Access control is described in RFC 403. Annealing Tm 58-72 C."
    )
    assert _web_fetch_refused(body) is False
    # The old predicate got this WRONG — kept here so the defect cannot return.
    assert _looks_refused(body) is True


def test_ordinary_success_and_byte_counts_are_not_refusals():
    for body in (
        "BsaI-HF v2: recognition site GGTCTC; add 1-3 spacer bases.",
        "wrote 4040 bytes in 12.403s",
    ):
        assert _web_fetch_refused(body) is False


def test_missing_result_is_not_a_refusal():
    assert _web_fetch_refused("") is False
