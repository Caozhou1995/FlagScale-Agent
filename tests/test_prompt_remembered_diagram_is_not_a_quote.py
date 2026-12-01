"""Regression lock: the REASON side of the guessed-veto family.

Measured 2026-12-01 (prompt e68190c1, job 2026-12-01__09-30-43): a trial quoted the
"recommend IS a requirement" clause verbatim ("Per E9, if NEB 'recommends' the clamp, it
should ship... but I couldn't read it") and then reversed on a RECALLED vendor diagram
("NEB's canonical figure shows the site at the 5' end ... Good -- omit") -> delivered
site@0 -> assert 0 >= 1 (reward 0). The element side was already identified; the gap was
the reason used to leave it out. These tests pin that closure.
"""

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC, PROMPT_BUDGET, prompt_len


def _static() -> str:
    return SYSTEM_PROMPT_STATIC


def test_remembered_diagram_is_not_a_quote_clause_present():
    s = _static()
    assert (
        "A remembered figure or diagram is not a quote: recalling what a vendor's diagram "
        '"shows" drops nothing.' in s
    )


def test_clause_sits_in_the_element_never_optional_paragraph():
    s = _static()
    anchor = "are labels, not quotes, so it ships each time the question returns."
    i = s.index(anchor)
    tail = s[i : i + 400]
    assert "A remembered figure or diagram is not a quote" in tail, (
        "the clause must follow the labels-are-not-quotes sentence, so it reads as the "
        "reason-side companion of the element-side rule"
    )


def test_clause_is_generic_no_task_vocabulary():
    s = _static()
    lowered = s.lower()
    for word in ("bsai", "ggtctc", "primer", "clamp", "oligotm"):
        assert word not in lowered, f"prompt must stay task-agnostic; found {word!r}"


def test_budget_still_holds():
    assert prompt_len() <= PROMPT_BUDGET
