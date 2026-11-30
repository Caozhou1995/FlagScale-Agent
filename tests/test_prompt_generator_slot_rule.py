"""Regression anchor for the GENERATOR-SLOT clause added at PARSED-FORM.

Evidence that motivated it (166 failed trials on one task):
  * 166/166 named the required element in their reasoning,
  * 150/166 then wrote a generator formula whose first token was the marker
    itself, with NO slot for that element,
  * a control run proved the element is independent and costs one character.
So the failure was neither difficulty nor knowledge: the intent never became a
slot in the line that generates the artifact. The clause says exactly that.
"""

from flagscale_agent.react import prompt as P


def _static() -> str:
    return P.SYSTEM_PROMPT_STATIC


def test_generator_slot_clause_is_present():
    s = _static()
    assert "not filling it" in s
    # the added sentence, verbatim
    assert (
        "A requirement your reasoning names is dropped unless it is a slot in the"
        " line that GENERATES the artifact; read that formula back." in s
    ), "the GENERATOR-SLOT sentence is missing from the static prompt"


def test_clause_sits_inside_parsed_form_not_in_a_new_section():
    s = _static()
    i_slot = s.find("Declaring a slot is not filling it")
    i_new = s.find("A requirement your reasoning names is dropped")
    assert i_slot != -1 and i_new != -1
    # same paragraph, immediately after the declaring/filling sentence
    assert 0 < i_new - i_slot < 400, (
        f"clause drifted away from PARSED-FORM (gap {i_new - i_slot} chars)")
