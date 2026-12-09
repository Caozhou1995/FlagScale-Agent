"""Pin the TWO-HALVES clause at the axis a live dna trial proved it was missing.

Evidence (trial dna-assembly__kh7oyC9, job 2026-12-09__14-54-33, prompt
a48d386c, reward=0, container's own installed bytes verified = a48d386c via the
pip wheel built at 14:55:35): the agent derived the BsaI cut geometry correctly,
resolved the enzyme's requirement on the DOWNSTREAM side only (one spacer
between the recognition site and the overhang), never asked what the enzyme
needs UPSTREAM of its site, and shipped all eight primers with the site at
offset 0 — "Every primer is 5'-GGTCTC + 1-nt spacer + 4-nt overhang + annealing
region-3'". Its one authority probe asked "is a spacer required?" — the nouns
its own draft already used — and a 403 on the vendor page left it answering
from recall.

The previous wording ("the flanking or context the reaction or runtime
requires") carried no side, so one modelled flank discharged it. The shipped
wording binds the requirement to the actor's own position and to EVERY side of
it.

Budget note: PROMPT_BUDGET is a fixed build constraint (56000 chars). At
a48d386c the prompt was 55978 chars, i.e. 22 free, so this clause was paid for
by REWORDING the existing phrase, not by appending prose — and no other
sentence was touched, because every earlier compression attempt broke a test
that pins a real requirement (source-is-not-a-comparison-side, red-direction,
unswept-boundary). If this test fails, the addition outgrew the budget: shorten
the clause, never raise the budget.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC  # noqa: E402

FLAT = " ".join(SYSTEM_PROMPT_STATIC.split())


def test_two_halves_clause_is_present():
    assert "A PROCESS HAS TWO HALVES" in FLAT
    assert "what must be true for it to RUN AT ALL" in FLAT


def test_the_second_half_binds_every_side_of_the_actor():
    """The axis the failing trial missed: a requirement at the actor's position."""
    assert "the actor must find, where it sits, what it needs" in FLAT
    assert "on EVERY side of itself" in FLAT


def test_side_blind_wording_is_gone():
    """Ablation anchor: the old phrasing carried no side, so it must not return.

    Verified red on the previous bytes (a48d386c): the old phrase is present
    there and the two new phrases are absent, so this file fails on that
    version rather than passing on any paraphrase.
    """
    assert "the flanking or context the reaction or runtime requires" not in FLAT


def test_authority_still_outranks_an_unmodelled_dimension():
    assert "where it states a rule your model cannot derive, the authority wins" in FLAT


def test_budget_is_not_exceeded():
    assert len(SYSTEM_PROMPT_STATIC) <= 56000
