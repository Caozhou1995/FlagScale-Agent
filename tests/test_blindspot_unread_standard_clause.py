"""An UNREAD standard is not evidence that it requires nothing.

Why this file exists (measured, not imagined): three consecutive dna-assembly
rounds failed on the SAME missing element — a required lead base before the
recognition site — while the agent's own reasoning shows it had the position
declared and then dropped it. Two verbatim decisions from jobdir
2026-11-28__21-09-11:

  "The blind-spot list says: ... It lists nothing about extra bases 5' of
   GGTCTC. Since the blind-spot reader (12 passes) didn't flag extra bases ...
   I'll go with [GGTCTC][1 nt spacer][4 nt overhang][annealing]."

The prompt already told the reader to sweep OUTSIDE the outermost named feature
(pinned in test_blindspot_anchor_side_clause.py since 2026-11-26), and that run
still produced no such line. The missing lever is the inference the agent then
makes: "the list is silent, therefore the element is not required". Kind 6 makes
that inference illegal — an unread standard's governed positions must be listed
as points to VERIFY, so silence can never be mistaken for a negative finding.
"""

import re

from flagscale_agent.react.tools.read_task_statement import _BLINDSPOT_PROMPT


def _flat(text):
    return " ".join(text.split())


def test_an_unread_standard_must_be_listed_not_dropped():
    flat = _flat(_BLINDSPOT_PROMPT)
    assert "never read" in flat
    assert "not reading it is not evidence it requires nothing" in flat
    assert "list it as one to VERIFY" in flat


def test_kind_six_is_numbered_after_the_tie_break_kind():
    flat = _flat(_BLINDSPOT_PROMPT)
    assert flat.index("5. A TIE-BREAK") < flat.index("6. A position a named standard")


def test_kind_six_names_no_domain_and_no_specific_artifact():
    """The clause must read as a general rule, not a hint about one task."""
    flat = _flat(_BLINDSPOT_PROMPT).lower()
    for banned in ("clamp", "primer", "ggtctc", "bsai", "nucleotide", "protein",
                   "dna", "flank"):
        assert banned not in flat, f"leaked {banned!r}"


def test_prompt_still_inside_its_size_bar():
    # 3600 is the bar pinned by the two sibling tests; this clause had to be
    # seated by compressing existing wording, never by raising the bar.
    assert len(_BLINDSPOT_PROMPT) <= 3600


# --- ablation: removing THIS clause must turn a test red ---------------------
def test_ablation_kind_six_removal_is_detected():
    a = _BLINDSPOT_PROMPT.index("  6. A position a named standard")
    b = _BLINDSPOT_PROMPT.index("HARD RULES", a)  # search AFTER a, not from 0
    ablated = _BLINDSPOT_PROMPT[:a] + _BLINDSPOT_PROMPT[b:]
    flat = _flat(ablated)
    assert "not reading it is not evidence it requires nothing" not in flat
    assert "list it as one to VERIFY" not in flat
    # the rest of the contract survives the ablation, so the red is this clause's
    assert "ANCHOR AND SIDE" in flat
    assert "carries it vs omits it" in flat
