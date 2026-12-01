"""An unsourced shape must not veto what the authority requires.

The governing rule: a requirement identified from the task text or a named
authority outranks any shape, format or exclusion the solver only assumes the
output must have. This locks the placement of that rule at the decision point
(E9), where an authority requirement competes with an assumed output shape.

The rule is stated in self-contained terms: it must not be expressed by
reference to any imagined downstream reader of the bytes. A prohibition that
names such a reader invites the solver to model that reader instead of
comparing the requirement against what it actually read.
"""

from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC as PROMPT


def _e9_segment() -> str:
    start = PROMPT.find("E9 AN UNREAD STANDARD")
    assert start != -1, "E9 block must exist"
    end = PROMPT.find("E10 A SELF-AUTHORED")
    assert end > start, "E10 must follow E9"
    return PROMPT[start:end]


def test_e9_names_the_assumed_shape_as_the_thing_that_must_not_veto():
    """The prohibition must live where the requirement-vs-shape competition is decided."""
    seg = _e9_segment().lower()
    assert "assume the output must have" in seg, (
        "E9 must name the assumed output shape as the loser of the competition"
    )
    assert "never vetoes an element the authority requires" in seg, (
        "E9 must state the verdict: the assumed shape never vetoes a sourced requirement"
    )


def test_e9_does_not_model_a_downstream_reader_of_the_bytes():
    """The rule must hold without any imagined consumer of the delivered bytes."""
    seg = _e9_segment().lower()
    for banned in ("consumer", "imagined parser", "grader", "scorer", "blind-grading"):
        assert banned not in seg, (
            f"E9 must not describe an imagined reader ({banned!r}): the rule is "
            "self-contained and must not depend on who reads the bytes"
        )


def test_close_out_clause_still_present():
    """Stating the rule at the decision point does not license deleting it at close-out."""
    assert "never a tolerance you chose yourself" in PROMPT
