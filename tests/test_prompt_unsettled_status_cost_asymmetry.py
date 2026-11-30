"""The UNSETTLED-STATUS rule: an element whose status is not yet decided is
resolved by cost asymmetry, not by a category label.

Why this exists (evidence, not taste): in the dna-assembly series, six
consecutive trials closed the 5'-flank requirement by label — "the canonical
Golden Gate primer format ... exactly starting with GGTCTC. Adding extra bases
is *optional* ... but not required" — and omitted it (reward=0, judge asserts
`i >= 1`). The one passing trial (trial foUfpXx) closed the same point the other
way: "To be safe, I'll add a spacer of several nt (e.g. 'ACGT' or 'gctc') 5' of
GGTCTC. The standard is 4-6 nt. Adding extra 5' bases is generally fine (they
get cut off)."

E9 already prices the two errors ("ignored bytes cost nothing, missing ones cost
the run") but only AFTER an element has been called required. The gap was the
unsettled state itself, which a label could silently settle the wrong way. The
clause makes that state decidable.

RULING RECORDED (2026-11-29): budget 52_400 -> 52_600, USER-AUTHORIZED +200
("(c)的话可以加，给提升200预算"), not paid for by shaving a live rule.
"""

from __future__ import annotations

import re

from flagscale_agent.react import prompt as p


def _static() -> str:
    return p.SYSTEM_PROMPT_STATIC


def test_unsettled_status_is_decided_by_cost_asymmetry():
    """The rule must be present and must name BOTH the mechanism and the tie."""
    body = _static()
    assert "STATUS is still unsettled" in body, (
        "the unsettled-status sentence is gone; without it a label can settle an "
        "undecided element the wrong way"
    )
    assert "cost asymmetry decides, not a label" in body, (
        "the sentence must name cost asymmetry AND exclude the label as a "
        "resolver; naming only one half leaves the label route open"
    )


def test_cost_asymmetry_names_both_sides():
    """A tie-break is only usable if both costs are stated concretely."""
    body = _static()
    assert "FIXED at ignored bytes" in body, (
        "the 'shipping is cheap' side is missing -- then 'include' looks risky"
    )
    assert "dropping risks the whole run" in body, (
        "the 'dropping is expensive' side is missing -- then omitting looks free"
    )


def test_a_guessed_consumer_ranks_last():
    """A guess at what a consumer checks must not outrank the domain.

    Observed twice on one prompt byte string: the solver named the element the
    field requires, quoted the clause forbidding the drop, then dropped it to fit
    a parser it had invented -- and called that a bet.
    """
    body = _static()
    assert "A shape nobody stated is never a shipping cost" in body, (
        "without this the shipping side can be re-priced against a guessed checker"
    )
    assert "below the domain standard" in body, (
        "the guess must be ranked BELOW the domain standard, not weighed against it"
    )
    assert "below the field's own convention" in body, (
        "field convention must win over the guess, not be traded off against it"
    )


def test_a_cut_called_safer_is_still_the_guessed_veto():
    """The shape that survived one round of the fix.

    Observed: one trial reasoned 'a grader might check the primer starts with
    <marker>; safer: start exactly with it' and dropped the field's element --
    the same guessed veto wearing a safety word instead of a probability word.
    A safety/cleanliness label with no quoted rule behind it is not a reason.
    """
    body = _static()
    assert 'IS an unjustified cut' in body, (
        "a guessed veto dressed as 'safer/cleaner/canonical' must be named"
    )
    assert 'no QUOTED rule behind it' in body, (
        "the only admissible ground for the cut must be a quoted rule"
    )


def test_the_label_route_stays_closed():
    """Regression guard on the historical failure shape: the label must not be
    promotable to a conclusion anywhere in the prompt."""
    body = _static()
    assert 'are labels, not quotes' in body, (
        "the STICKY sentence must keep calling optional/recommended/typical/"
        "canonical *labels* rather than findings"
    )
    # The rule must not itself reintroduce a label-based escape hatch.
    banned = re.compile(r"canonical[^.]{0,40}\btherefore\b", re.IGNORECASE)
    assert not banned.search(body), (
        "a 'canonical therefore ...' construction re-opens the label route"
    )


def test_budget_holds_with_the_new_clause():
    assert p.prompt_len() <= p.PROMPT_BUDGET < 60_000
