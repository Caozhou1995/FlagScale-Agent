"""Pin the TWO-HALVES clause at the axis a live dna trial proved it was missing.

Evidence (trial dna-assembly__kh7oyC9, job 2026-12-09__14-54-33, prompt
a48d386c, reward=0): the agent derived the cut geometry correctly, resolved
the enzyme's requirement on the DOWNSTREAM side (a spacer between the site and
the overhang), never asked about the UPSTREAM side, and delivered every primer
with the recognition site at offset 0 — "Every primer is 5'-GGTCTC + 1-nt
spacer + 4-nt overhang + annealing region-3'". A 403 on the vendor page left it
recalling one sub-rule and calling the authority satisfied.

So the clause must say two things it did not say before (a48d386c wording only
said "the flanking or context the reaction or runtime requires"):
  1. the actor needs what it needs on EVERY side of where it sits, and the side
     the model never names is the side never asked about;
  2. the object's parts are enumerated as the FIELD builds it, each part being a
     slot the named authority may constrain — not the nouns one's own draft
     already uses.

Each assertion binds a distinct phrase, so a paraphrase that drops one of the
two ideas turns this file red. The negative assertion is the ablation anchor:
re-wording back to the old, side-blind phrasing must fail here.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC  # noqa: E402

FLAT = " ".join(SYSTEM_PROMPT_STATIC.split())


def test_two_halves_clause_is_present():
    assert "A PROCESS HAS TWO HALVES" in FLAT
    assert "what must be true for it to RUN AT ALL" in FLAT


def test_clause_binds_every_side_of_the_actor():
    assert "on EVERY side of itself" in FLAT
    assert "what you settle downstream says nothing about upstream" in FLAT
    assert "the side your model never names is the side you never asked" in FLAT


def test_clause_enumerates_parts_as_the_field_builds_them():
    assert "Enumerate the object's parts as the FIELD builds it" in FLAT
    assert "each part is a slot the named authority may constrain" in FLAT
    assert "not from the nouns your own draft uses" in FLAT


def test_side_blind_wording_is_gone():
    """Ablation anchor: the old phrasing carried no side, so it must not return."""
    assert "the flanking or context the reaction or runtime requires" not in FLAT


def test_authority_still_outranks_an_unmodelled_dimension():
    assert "where it states a rule your model cannot derive, the authority wins" in FLAT
