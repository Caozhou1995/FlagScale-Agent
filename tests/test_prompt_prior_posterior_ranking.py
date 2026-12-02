"""E9 must open with the prior/posterior RANKING rule, not merely somewhere.

Measured 2026-12-02: the same element (a requirement the model knew from
practice, dropped because it assumed the deliverable's checker would not want
it) kept coming back while the relevant prohibition sat at the END of E9.
The fix is positional: the ranking rule is the FIRST sentence of E9, so it is
read at the moment the axis is decided rather than at close-out.

This test locks: (a) the rule exists, (b) it is the first sentence of the E9
paragraph (order, not just presence), (c) the four claims the user's ruling
pins are present, and (d) no term borrowed from a deployed checker.
"""
import re

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC, prompt_len, PROMPT_BUDGET

FLAT = re.sub(r"\s+", " ", SYSTEM_PROMPT_STATIC)


def _e9_paragraph() -> str:
    """The E9 paragraph as one line."""
    m = re.search(r"E9 AN UNREAD STANDARD IS NOT A PROBABILITY\..*?(?=\n\nE10 |\Z)", FLAT)
    assert m, "E9 paragraph not found"
    return m.group(0)


def test_the_ranking_rule_exists():
    assert "A PRIOR IS NOT EVIDENCE; A POSTERIOR OUTRANKS IT." in FLAT


def test_it_is_the_first_sentence_of_e9_not_its_tail():
    """ORDER, asserted on the bytes: the rule precedes the E9 heading's body."""
    para = _e9_paragraph()
    body = para.split("PROBABILITY.", 1)[1]
    assert "A PRIOR IS NOT EVIDENCE" in body
    # ...and no other E-section sentence separates it from the heading.
    before = SYSTEM_PROMPT_STATIC.split("A PRIOR IS NOT EVIDENCE")[0]
    tail = before.rsplit("E9 AN UNREAD STANDARD", 1)
    assert len(tail) == 2, "the ranking rule must sit AFTER the E9 heading"
    assert len(tail[1].strip(" .\n")) <= len("IS NOT A PROBABILITY"), (
        "nothing but the E9 heading may precede the ranking rule"
    )


def test_the_four_claims_of_the_ruling_are_present():
    # 1. a prior is not evidence
    assert "are priors - none decides an axis" in FLAT
    # 2. a posterior is something you READ and can point at
    assert "A posterior is a line you READ and can point at" in FLAT
    # 3. a posterior outranks a prior
    assert "It outranks any prior" in FLAT
    # 4. no posterior => the prior is unusable; ship strictest, labelled
    assert "With no posterior the prior is unusable" in FLAT
    assert "ship the strictest reading labelled UNCONSULTED" in FLAT
    # 5. an unprinted "posterior" is still a prior (the self-deception guard)
    assert "A 'posterior' you did not print is a prior wearing its name" in FLAT


def test_no_deployed_checker_is_named_in_the_rule():
    low = FLAT.lower()
    assert "grader" not in low
    assert "consumer" not in low


def test_budget_still_holds():
    assert prompt_len() <= PROMPT_BUDGET
