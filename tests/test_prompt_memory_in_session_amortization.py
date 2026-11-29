"""§8 must state the IN-SESSION amortization, not only the cross-session one.

The old heading said "THE LOOP ACROSS SESSIONS", which framed memory as
cross-session only.  The load-bearing claim is wider: a fixed fact read once
and written down makes every later use a lookup instead of a re-derivation —
and the cost of NOT doing it is paid inside the same session.

Evidence (2026-11-29): one verifier's assert form was re-read a dozen times
across consecutive turns; the first read was durable, every later read was
pure waste.  A memory key would have replaced all of them.
"""
import re

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC as S


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _section8() -> str:
    n = _norm(S)
    a = n.index("════ 8.")
    b = n.index("════ 9.")
    return n[a:b]


def test_heading_names_both_scopes():
    s = _section8()
    assert "in-session" in s, "heading must name the in-session scope"
    assert "across sessions" in s, "heading must keep the cross-session scope"


def test_in_session_amortization_is_stated():
    s = _section8()
    assert "within one session" in s
    assert "look it up" in s or "looked up" in s, "the lookup payoff must be named"


def test_the_cost_asymmetry_survives():
    """The pre-existing rule must NOT have been compressed away."""
    s = _section8()
    assert "a recall costs seconds" in s
    assert "the failure it prevents costs the run" in s


def test_memory_before_walking_a_tree_survives():
    s = _section8()
    assert _norm("Read that file directly instead of scanning a tree") in s
