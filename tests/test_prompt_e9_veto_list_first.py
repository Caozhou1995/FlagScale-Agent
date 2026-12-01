"""E9 must open with the operational veto list, not close with it.

Observed on one prompt byte string: the solver read E9's abstract opening
(unreachable is not absent / ignored bytes cost nothing), then re-opened the
question with a label ("canonical", "most common convention", "what a
reference solution would do") -- and dropped the element. The operational list
naming those labels was the LAST sentence of the block, so it never entered
the decision. This guard pins the list near the top of E9.
"""
from flagscale_agent.react.prompt import SYSTEM_PROMPT_STATIC as S

FLAT = " ".join(S.split())


def _e9():
    return FLAT[FLAT.index("E9 AN UNREAD"):FLAT.index("E10 A SELF")]


def test_the_veto_list_opens_e9():
    """The list must be in the first two sentences of E9."""
    e9 = _e9()
    # sentence boundary: the title sentence ends at the first '. ' after E9
    first_two = e9.split(". ")[0] + ". " + e9.split(". ")[1]
    assert "unjustified cut" in first_two, (
        "the list of forbidden cut-labels must sit in E9's opening, not its tail"
    )
    assert "what a reference solution would do" in first_two, (
        "the reference-solution label is one of the operational reasons observed; "
        "it must be named where the decision is made"
    )


def test_the_veto_list_precedes_the_abstract_sentences():
    """Order, not mere presence: the list must come BEFORE the abstractions."""
    e9 = _e9()
    cut = e9.index("unjustified cut")
    for later in (
        "unreachable is not absent",
        "Ignored bytes cost nothing",
        "ORDER IS NOT NEGOTIABLE",
        "A self-authored prohibition",
    ):
        assert cut < e9.index(later), (
            f"the veto list must precede {later!r}; a list placed after the "
            "abstractions is read only by a solver that already agreed"
        )
