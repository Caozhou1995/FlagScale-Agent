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
    assert "none decides an axis" in FLAT
    # 2. a posterior is something you READ and can point at
    assert "A posterior is a line you READ and can point at" in FLAT
    # 3. a posterior outranks a prior
    assert "A POSTERIOR OUTRANKS IT" in FLAT
    # 4. no posterior => the prior is unusable; GO GET ONE, and there is no
    #    "labelled gap" exit: user ruling forbids 降级/labelled gap/NOT VERIFIED
    #    /UNCONSULTED wording in prompt+guards, because an agent rewrites a
    #    decided element as a "labelled gap" and ships without it (T1 = 0).
    #    Assert the live clause AND the absence of the banned exit, so this
    #    test goes RED if the escape hatch is reintroduced.
    assert "With no posterior the prior is unusable" in FLAT
    assert "go get one" in FLAT
    for banned in ("labelled UNCONSULTED", "NOT VERIFIED", "labelled gap"):
        assert banned not in FLAT, banned
    # 5. the self-deception guard: your OWN earlier reasoning is a prior, so
    #    re-reading it is not verification. It now lives in the
    #    PriorPosterior injection (delivered every 5 calls), not the prompt;
    #    assert it where it is actually shipped.
    from flagscale_agent.react.guard.prior_posterior import PriorPosteriorGuard
    g = re.sub(r"\s+", " ", PriorPosteriorGuard()._text(5))
    assert "YOUR OWN EARLIER REASONING AND YOUR THINKING LOG ARE PRIORS TOO" in g
    assert "thinking_search / recall_search establish a PRIOR, never a posterior" in g


def test_no_deployed_checker_is_named_in_the_rule():
    low = FLAT.lower()
    assert "grader" not in low
    assert "consumer" not in low


def test_budget_still_holds():
    assert prompt_len() <= PROMPT_BUDGET


def test_truth_is_named_before_arithmetic():
    """The rule must teach a PRINCIPLE (what the quantity IS) before any rule
    about numbers. Measured this batch: trials that computed first and
    justified afterwards produced mid-air numbers, while the one trial that
    stated the physical thing first landed both axes.

    This claim moved out of the (56000-char capped) prompt into the
    PriorPosterior injection, which is re-delivered every 5 tool calls. Assert
    it at its shipped location, so the test still fails if the principle is
    dropped anywhere.
    """
    from flagscale_agent.react.guard.prior_posterior import PriorPosteriorGuard
    g = re.sub(r"\s+", " ", PriorPosteriorGuard()._text(5))
    assert "TRUTH FIRST" in g
    assert "BEFORE you pick a formula" in g
    assert "When the definition and your convenient formula disagree, the definition wins" in g
    assert "you are not ready to compute, you are ready to go read" in g
