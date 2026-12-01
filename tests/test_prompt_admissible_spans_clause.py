"""WHEN ONE QUANTITY ADMITS SEVERAL SPANS, THE SPAN IS NOT YOURS TO CHOOSE.

Regression guard for the section-3 span clause. It pins the CURRENT prompt.py
wording so the clause cannot decay back into silence, and it can go RED: the
phrases asserted below appear only in that clause.

Motivating measurement (2-trial batch, both trials): both cleared the
structural axis every earlier trial failed, both kept every per-quantity value
inside its absolute bounds, and both failed ONE bound — the disagreement
between a pair of values. Per-fragment recomputation showed the failing
fragment was the only one whose contract span carries an overlap the
definition's own words add, while the solver's self-check used the bare tract
and read INSIDE the bound on both sides. So the defect was span choice, not
arithmetic: a check that shares the solver's assumed span cannot see it.

Gates, all must hold against current bytes:
  1. ANTI-DECAY: header + the load-bearing sentences present verbatim.
  2. THE RULE IS ACTIONABLE: it says compute each span and ship the one that
     clears the bound under all — not merely "be careful about spans".
  3. NO TASK LITERAL: stated generically (no benchmark name, no domain noun,
     no numeric task bound) — that would be leakage into the graded prompt.
"""

import re
from pathlib import Path

PROMPT = Path(__file__).resolve().parents[1] / "flagscale_agent" / "react" / "prompt.py"
TEXT = PROMPT.read_text(encoding="utf-8")

_HEADER = "WHEN ONE QUANTITY ADMITS SEVERAL SPANS, THE SPAN IS NOT YOURS TO CHOOSE"


def _clause() -> str:
    start = TEXT.find(_HEADER)
    assert start != -1, "span clause header missing from prompt.py"
    return TEXT[start:].split("\n\n")[0]


def test_clause_present():
    c = _clause()
    assert c, "empty clause"
    # It must live in section 3 (the measurement loop), beside the
    # wrong-side-of-a-bar verdict rule it refines.
    sec3 = TEXT.index("════ 3. THE LOOP ON A MEASUREMENT")
    sec4 = TEXT.index("════ 4. THE LOOP ON A FIELD")
    assert sec3 < TEXT.index(_HEADER) < sec4


def test_states_the_span_is_not_the_solver_to_choose():
    c = _clause()
    assert "THE SPAN IS NOT YOURS TO CHOOSE" in c
    assert "the span you ASSUMED" in c


def test_names_the_silent_green_failure():
    """The specific failure mode: a self-check on the wrong span reads green."""
    c = _clause()
    assert "your check reads green, the comparison reads longer" in c


def test_demands_every_admissible_span():
    """Actionable, not advisory: compute each, ship the one clearing under all."""
    c = _clause()
    assert "Satisfy EVERY span" in c
    assert "ship the one clearing the bound under all" in c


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
    assert "settle EACH END on its own" in c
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
