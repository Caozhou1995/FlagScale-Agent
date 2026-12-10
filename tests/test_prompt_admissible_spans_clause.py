"""The definition fixes the span, not the solver -- and EVERY admissible span
must clear the bound.

Regression guard for the section-3 span rule. It pins the CURRENT prompt.py
wording so the rule cannot decay back into silence, and it can go RED: the
phrases asserted below appear only in this stretch of §3(b).

Motivating measurement (2-trial batch, both trials): both cleared the
structural axis every earlier trial failed, both kept every per-quantity value
inside its absolute bounds, and both failed ONE bound — the disagreement
between a pair of values. Per-fragment recomputation showed the failing
fragment was the only one whose contract span carries an overlap the
definition's own words add, while the solver's self-check used the bare tract
and read INSIDE the bound on both sides. So the defect was span choice, not
arithmetic: a check that shares the solver's assumed span cannot see it.

Gates, all must hold against current bytes:
  1. ANTI-DECAY: the load-bearing sentences present verbatim, inside §3.
  2. THE RULE IS ACTIONABLE: it says compute each span and ship the one that
     clears the bound under all — not merely "be careful about spans".
  3. NO TASK LITERAL: stated generically (no benchmark name, no domain noun,
     no numeric task bound) — that would be leakage into the graded prompt.

Shape note: this rule used to be a standalone ALL-CAPS paragraph. It was folded
into §3(b) as the same sentences at the same weight as the rest of the
paragraph, so the slice below starts at its first sentence and ends at the next
sub-section marker instead of at a header.
"""

import re
from pathlib import Path

PROMPT = Path(__file__).resolve().parents[1] / "flagscale_agent" / "react" / "prompt.py"
TEXT = PROMPT.read_text(encoding="utf-8")

_HEAD = "The span that matters is the one the MATERIAL forms"
_NEXT_SECTION = "(b2) A REJECTED READING"


def _clause() -> str:
    start = TEXT.find(_HEAD)
    assert start != -1, "span rule head missing from prompt.py"
    end = TEXT.find(_NEXT_SECTION, start)
    assert end != -1, "span rule has no following (b2) marker -- prompt shape changed"
    return TEXT[start:end]


def test_clause_present():
    c = _clause()
    assert len(c) > 900, f"span rule body unexpectedly short: {len(c)} chars"
    # It must live in section 3 (the measurement loop), beside the
    # wrong-side-of-a-bar verdict rule it refines.
    sec3 = TEXT.index("════ 3. THE LOOP ON A MEASUREMENT")
    sec4 = TEXT.index("════ 4. THE LOOP ON A FIELD")
    assert sec3 < TEXT.index(_HEAD) < sec4


def test_states_the_span_is_not_the_solver_to_choose():
    c = _clause()
    # The span comes from the material's own definition, not from what the
    # solver meant to write.
    assert "not the one you meant to write" in c
    assert "what pairs or parses is decided by the material at the junction" in c
    # And when it is not the solver's to pick, both readings are carried.
    assert "where the material leaves it open, never settle on the convenient end" in c
    assert "compute under BOTH spans" in c


def test_a_label_is_not_the_taking_part_set():
    """The name a statement puts on a segment marks where it was placed, not
    what participates in the process (the 2026-12-10 loss: the region the task
    calls the annealing region is only the region the designer put there)."""
    c = _clause()
    assert "never by the name you or the statement gave it" in c
    assert "a label marks where a part was placed, not what takes part" in c


def test_parse_back_is_not_a_measured_boundary():
    """Reading the artifact back does not turn your own slice into the
    material's span; that conflation is the other half of the same loss."""
    c = _clause()
    assert "Reading the region back from bytes does not settle it" in c
    assert "a slice at your own offset is still your offset" in c


def test_names_the_silent_green_failure():
    """The specific failure mode: a self-check on the wrong span reads green."""
    c = _clause()
    assert "your check reads green while the comparison reads longer" in c


def test_demands_every_admissible_span():
    """Actionable, not advisory: compute each, ship the one clearing under all."""
    c = _clause()
    assert "Satisfy EVERY span" in c
    assert "ship the one clearing all bounds" in c


def test_settles_each_end_independently():
    """A width-only rule is one-sided: the defining words may NARROW the tract.

    Measured basis for this assertion: a solver that held two columns of one
    quantity — the bare tract and the tract plus a symmetric +4 on both ends —
    read inside the bound on both, while the contract's asymmetric span (one end
    extended by 4, the other by 0, fixed per end by the template's own bases)
    read outside it. The clause must therefore say the ends are settled
    separately and that width is not the only direction.
    """
    c = _clause()
    assert "may narrow as readily as widen" in c
    assert "settle EACH END" in c
    assert "one end may extend where the other does not" in c
    # The retired one-sided form is gone: on its own it licensed a symmetric guess.
    assert "the widest they admit" not in c


def test_no_task_literal():
    """Generic wording only: no graded-task identity or domain noun."""
    low = _clause().lower()
    for token in (
        "dna",
        "primer",
        "clamp",
        "overhang",
        "anneal",
        "oligotm",
        "bsai",
        "ggtctc",
        "tm",
        "terminal-bench",
    ):
        assert not re.search(r"\b" + re.escape(token) + r"\b", low), (
            f"task literal {token!r} leaked into the span clause")
