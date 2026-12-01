"""The net-awareness advisory must point at external gain, not at recall.

Measured 2026-12-01: runs that could not fetch a vendor document fell back on
their OWN memory of that document's figure, and the resulting answers differed
across identical runs (same prompt bytes, 2/2 -> 1/2). Recall has variance;
a fetched line does not. The advisory therefore has to name the search path
that exists and say plainly that a remembered figure is not a reading.
"""

from flagscale_agent.react.guard.net_awareness import _MESSAGE


def test_advisory_names_the_search_mode_as_a_route():
    assert "web_fetch(query=" in _MESSAGE
    assert "snippets" in _MESSAGE


def test_advisory_says_recall_is_not_evidence():
    low = _MESSAGE.lower()
    assert "remember" in low
    assert "not a reading" in low or "not evidence" in low


def test_advisory_mentions_the_two_measured_obstacles():
    low = _MESSAGE.lower()
    assert "403" in _MESSAGE
    assert "proxy" in low and "5xx" in low
